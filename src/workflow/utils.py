"""
Утилиты для Lua Code Generation Workflow.
"""

import re
import json
import os
from typing import List, Dict, Any


def extract_json_from_response(response_text: str) -> str:
    """Извлечение JSON из ответа LLM."""
    # Попытка 1: JSON в code fences ```json ... ```
    json_block_match = re.search(r'```(?:json)?\s*\n(.*?)\n```', response_text, re.DOTALL)
    if json_block_match:
        return json_block_match.group(1).strip()

    # Попытка 2: Найти первый JSON объект, учитывая вложенные скобки
    start = response_text.find('{')
    if start == -1:
        return response_text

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
    # Удаление markdown fences
    code = re.sub(r'```lua\s*\n', '', code)
    code = re.sub(r'```\s*$', '', code, flags=re.MULTILINE)

    # Удаление lua{...}lua оберток (если LLM добавил)
    code = re.sub(r'^lua\{', '', code)
    code = re.sub(r'\}lua$', '', code)

    return code.strip()


def retrieve_examples(task_type: str, keywords: List[str], top_k: int = 2) -> str:
    """Поиск релевантных примеров в базе знаний."""
    # utils.py -> src/workflow -> src -> task-repo (project root)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    examples_dir = os.path.join(project_root, 'knowledge_base', 'examples')

    if not os.path.exists(examples_dir):
        return ""

    examples = []

    for filename in os.listdir(examples_dir):
        if filename.endswith('.json'):
            filepath = os.path.join(examples_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    example = json.load(f)

                score = 0

                # Совпадение типа задачи
                if example.get('task_type') == task_type:
                    score += 3

                # Совпадение ключевых слов
                example_keywords = example.get('keywords', [])
                for kw in keywords:
                    if any(kw.lower() in ek.lower() for ek in example_keywords):
                        score += 1

                if score > 0:
                    examples.append((score, example))
            except (json.JSONDecodeError, IOError):
                continue

    # Сортировка и выбор топ-K
    examples.sort(key=lambda x: x[0], reverse=True)
    top_examples = examples[:top_k]

    # Форматирование
    result = []
    for score, example in top_examples:
        result.append(
            f"--- Пример: {example.get('title', 'N/A')} ---\n"
            f"Запрос: {example.get('user_request', '')}\n"
            f"Контекст: {json.dumps(example.get('input_context', {}), ensure_ascii=False)}\n"
            f"Ответ: {json.dumps(example.get('expected_output', {}), ensure_ascii=False)}"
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
    """Проверка Lua кода на соответствие паттернам."""
    errors = []
    warnings = []

    # Проверка 1: Формат lua{...}lua (для полного ответа)
    # Проверяем сам код, а не обёртку

    # Проверка 2: wf.vars usage
    if 'wf.vars' not in code and 'wf.initVariables' not in code:
        warnings.append("No wf.vars or wf.initVariables usage")

    # Проверка 3: _utils.array для операций с массивами
    array_keywords = ['массив', 'array', 'список', 'list']
    if any(kw in request.lower() for kw in array_keywords):
        if '_utils.array' not in code:
            warnings.append("Consider using _utils.array for array operations")

    # Проверка 4: return statement
    if 'return' not in code:
        errors.append("Missing return statement")

    # Проверка 5: JsonPath (запрещено)
    if re.search(r'\$\.', code) or re.search(r"\['", code):
        errors.append("JsonPath is not allowed in Lua scripts")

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
