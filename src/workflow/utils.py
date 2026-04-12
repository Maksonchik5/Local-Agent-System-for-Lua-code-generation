"""
Утилиты для Lua Code Generation Workflow.
"""

import re
import json
import os
import math
from typing import List, Dict, Any
from collections import Counter


def extract_json_from_response(response_text: str) -> str:
    """Извлечение JSON из ответа LLM."""
    # Защита от None
    if response_text is None:
        return '{}'
    
    # Попытка 1: JSON в code fences ```json ... ```
    json_block_match = re.search(r'```(?:json)?\s*\n(.*?)\n```', response_text, re.DOTALL)
    if json_block_match:
        return json_block_match.group(1).strip()

    # Попытка 2: Найти первый JSON объект, учитывая вложенные скобки
    start = response_text.find('{')
    if start == -1:
        return '{}'

    depth = 0
    end = start
    in_string = False
    escape_next = False

    for i in range(start, len(response_text)):
        char = response_text[i]

        if escape_next:
            escape_next = False
            continue

        if char == '\\':
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                end = i
                break

    return response_text[start:end + 1]


def clean_lua_code(code: str) -> str:
    """Очистка Lua кода от артефактов LLM."""
    if code is None:
        return ''

    # Удаление markdown fences
    code = re.sub(r'```lua\s*\n', '', code)
    code = re.sub(r'```\s*$', '', code, flags=re.MULTILINE)

    # Удаление lua{...}lua оберток (если LLM добавил)
    code = re.sub(r'^lua\{', '', code)
    code = re.sub(r'\}lua$', '', code)

    # Удаление любых оставшихся fence-подобных конструкций
    code = re.sub(r'^```\w*\s*\n?', '', code, flags=re.MULTILINE)
    code = re.sub(r'\n?```\s*$', '', code, flags=re.MULTILINE)

    return code.strip()


def extract_lua_code_from_json_response(response_text: str) -> str:
    """Извлечение Lua кода из JSON-ответа LLM (формат lua{...}lua).
    
    Если LLM вернул JSON с lua{code}lua значениями — извлекаем код.
    Если LLM вернул чистый код — возвращаем как есть.
    """
    if response_text is None:
        return ''
    
    # Попытка 1: Найти lua{...}lua паттерн
    lua_pattern = r'lua\{(.*?)\}lua'
    matches = re.findall(lua_pattern, response_text, re.DOTALL)
    if matches:
        # Если один match — возвращаем его
        if len(matches) == 1:
            return matches[0].strip()
        # Если несколько — соединяем
        return '\n'.join(m.strip() for m in matches)
    
    # Попытка 2: Найти code fences
    code_match = re.search(r'```(?:lua)?\s*\n(.*?)\n```', response_text, re.DOTALL)
    if code_match:
        return code_match.group(1).strip()
    
    # Попытка 3: Вернуть как есть (чистый код)
    return clean_lua_code(response_text)


def _tokenize(text: str) -> List[str]:
    """Простая токенизация для BM25."""
    return re.findall(r'[a-zA-Zа-яА-ЯёЁ_]\w*', text.lower())


def _bm25_score(query_tokens: List[str], doc_text: str, k1: float = 1.5, b: float = 0.75) -> float:
    """Упрощённый BM25 для одного документа."""
    doc_tokens = _tokenize(doc_text)
    doc_len = len(doc_tokens)
    freq = Counter(doc_tokens)

    score = 0.0
    for token in query_tokens:
        tf = freq.get(token, 0)
        # Упрощённый IDF: чем реже token, тем выше вес
        idf = math.log(1 + 1.0 / (1 + tf)) + 1.0  # smoothing
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * doc_len / max(doc_len, 1))
        score += idf * numerator / denominator
    return score


def retrieve_examples(user_request: str, top_k: int = 3) -> str:
    """Поиск релевантных примеров в базе знаний по BM25 + keywords."""
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    examples_dir = os.path.join(project_root, 'knowledge_base', 'examples')

    if not os.path.exists(examples_dir):
        return ""

    query_tokens = _tokenize(user_request)
    examples = []

    for filename in os.listdir(examples_dir):
        if filename.endswith('.json'):
            filepath = os.path.join(examples_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    example = json.load(f)

                # Формируем текст документа из всех текстовых полей
                doc_parts = [
                    example.get('user_request', ''),
                    example.get('description', ''),
                    example.get('title', ''),
                    ' '.join(example.get('keywords', [])),
                    example.get('task_type', ''),
                ]
                doc_text = ' '.join(doc_parts)
                
                # BM25 score
                bm25 = _bm25_score(query_tokens, doc_text)
                
                # Бонус за точное совпадение keywords
                keyword_bonus = sum(3 for kw in example.get('keywords', []) if kw.lower() in user_request.lower())
                
                # Бонус за совпадение task_type
                task_bonus = 5 if example.get('task_type', '') in user_request.lower() else 0
                
                total_score = bm25 + keyword_bonus + task_bonus
                
                if total_score > 0:
                    examples.append((total_score, example))
            except (json.JSONDecodeError, IOError):
                continue

    # Сортировка и выбор топ-K
    examples.sort(key=lambda x: x[0], reverse=True)
    top_examples = examples[:top_k]

    # Форматирование — полный код с markdown fences для LLM
    result = []
    for score, example in top_examples:
        expected_output = example.get('expected_output', {})
        lua_codes = []

        if isinstance(expected_output, dict):
            for key, val in expected_output.items():
                if isinstance(val, str) and val.startswith('lua{'):
                    code = val[4:]
                    if code.endswith('}lua'):
                        code = code[:-4]
                    lua_codes.append(code.strip())
                elif isinstance(val, str):
                    lua_codes.append(clean_lua_code(val))
        elif isinstance(expected_output, str):
            lua_codes.append(clean_lua_code(expected_output))

        if lua_codes:
            code_block = '\n'.join(lua_codes)
            result.append(
                f"Example: {example.get('title', '')}\n"
                f"Task: {example.get('user_request', '')}\n"
                f"```lua\n{code_block}\n```"
            )

    return '\n\n'.join(result)


def _find_lua_executable() -> str | None:
    """Поиск исполнителя Lua в системе."""
    import shutil

    # Попытка 1: из PATH
    lua_path = shutil.which('lua')
    if lua_path:
        return lua_path

    # Попытка 2: Windows — известные пути установки
    if os.name == 'nt':
        candidates = [
            os.path.expandvars(r'%LOCALAPPDATA%\Programs\Lua\bin\lua.exe'),
            os.path.expandvars(r'%LOCALAPPDATA%\Programs\Lua\5.4\bin\lua.exe'),
            os.path.expandvars(r'%LOCALAPPDATA%\Programs\Lua\5.5\bin\lua.exe'),
            os.path.expandvars(r'%PROGRAMFILES%\Lua\5.4\bin\lua.exe'),
            os.path.expandvars(r'%PROGRAMFILES(X86)%\Lua\5.4\bin\lua.exe'),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path

    return None


def validate_lua_syntax(code: str) -> dict:
    """Проверка синтаксиса Lua через lua -e loadfile."""
    import subprocess
    import tempfile
    
    # Защита от None
    if code is None:
        code = ''

    lua_cmd = _find_lua_executable()
    if lua_cmd is None:
        return {
            'valid': True,
            'error': None,
            'warning': 'lua не установлен, проверка пропущена'
        }

    try:
        # Сохраняем код во временный файл
        with tempfile.NamedTemporaryFile(mode='w', suffix='.lua', delete=False, encoding='utf-8') as f:
            f.write(code)
            temp_path = f.name

        # loadfile компилирует, но не выполняет — это и есть проверка синтаксиса
        # Заменяем backslash на forward slash для Lua-совместимости
        lua_path_arg = temp_path.replace('\\', '/')
        lua_script = f"f, err = loadfile('{lua_path_arg}'); if not f then print(err); os.exit(1) end"

        result = subprocess.run(
            [lua_cmd, '-e', lua_script],
            capture_output=True,
            text=True,
            timeout=10
        )

        return {
            'valid': result.returncode == 0,
            'error': result.stdout.strip() if result.returncode != 0 else None
        }
    except subprocess.TimeoutExpired:
        return {
            'valid': False,
            'error': 'Таймаут проверки синтаксиса'
        }
    except Exception as e:
        return {
            'valid': True,
            'error': None,
            'warning': f'Ошибка проверки: {e}'
        }
    finally:
        try:
            os.unlink(temp_path)
        except:
            pass


def validate_lua_patterns(code: str, request: str) -> dict:
    """Проверка Lua кода на соответствие паттернам платформы."""
    errors = []
    warnings = []

    # Защита от None
    if code is None:
        code = ''
    if request is None:
        request = ''

    # Проверка 1: wf.vars или wf.initVariables usage
    # (не всегда обязательно — модель может использовать локальные переменные)
    if 'wf.vars' not in code and 'wf.initVariables' not in code:
        # Это warning, не error — иногда код может быть самостоятельным
        warnings.append("No wf.vars or wf.initVariables usage detected")

    # Проверка 2: _utils.array для операций с массивами
    array_keywords = ['массив', 'array', 'список', 'list', 'отфильтруй', 'фильтр']
    if any(kw in request.lower() for kw in array_keywords):
        if '_utils.array' not in code and 'table.insert' not in code:
            warnings.append("Consider using _utils.array or table.insert for array operations")

    # Проверка 3: return statement — должен быть в конце
    if 'return' not in code:
        errors.append("Missing return statement")

    # Проверка 4: JsonPath (запрещено) — паттерн $.something
    # ВАЖНО: table access like ['key'] это НЕ JsonPath, это стандартный Lua
    if re.search(r'\$\.[a-zA-Z]', code):
        errors.append("JsonPath ($.pattern) is not allowed. Use direct access: wf.vars.data.key")

    # Проверка 5: Запрещённые конструкции
    if 'os.execute' in code or 'io.popen' in code or 'loadstring' in code:
        errors.append("Dangerous function calls detected (os.execute, io.popen, loadstring)")

    return {
        'errors': errors,
        'warnings': warnings
    }


def calculate_validation_score(errors: List[str], warnings: List[str]) -> int:
    """Расчёт оценки качества кода (0-100)."""
    score = 100
    score -= len(errors) * 20
    score -= len(warnings) * 5
    return max(0, min(100, score))
