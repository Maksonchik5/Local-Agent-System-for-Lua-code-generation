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


# Кэшируем индекс BM25 при первом вызове
_bm25_index = None


def _build_bm25_index(examples_dir: str) -> dict:
    """Строим упрощённый BM25 индекс по всей базе примеров."""
    global _bm25_index
    if _bm25_index is not None:
        return _bm25_index

    docs = []  # list of (doc_tokens_set, example)
    N = 0

    for filename in os.listdir(examples_dir):
        if not filename.endswith('.json'):
            continue
        filepath = os.path.join(examples_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                example = json.load(f)
            doc_parts = [
                example.get('user_request', ''),
                example.get('description', ''),
                example.get('title', ''),
                ' '.join(example.get('keywords', [])),
            ]
            doc_text = ' '.join(doc_parts)
            tokens = set(_tokenize(doc_text))
            docs.append((tokens, example, filename))
            N += 1
        except (json.JSONDecodeError, IOError):
            continue

    # Считаем document frequency для каждого термина
    df = Counter()
    for tokens, _, _ in docs:
        for token in tokens:
            df[token] += 1

    _bm25_index = {'docs': docs, 'N': N, 'df': df}
    return _bm25_index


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
    """Поиск релевантных примеров в базе знаний по BM25 + keywords.

    Улучшения:
    1. Настоящий BM25 с IDF по корпусу (редкие термины получают больший вес)
    2. Порог минимального score — отсеивает отдалённые примеры
    3. Исправлен task_bonus — по сопоставлению с запросом, не с task_type
    4. Максимум top_k, но только если score >= min_score
    """
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    examples_dir = os.path.join(project_root, 'knowledge_base', 'examples')

    if not os.path.exists(examples_dir):
        return ""

    query_tokens = _tokenize(user_request)
    if not query_tokens:
        return ""

    # Строим/получаем индекс
    index = _build_bm25_index(examples_dir)
    N = index['N']
    df = index['df']
    avg_doc_len = sum(len(tokens) for tokens, _, _ in index['docs']) / max(N, 1)

    # Скоринг
    examples = []
    k1, b = 1.5, 0.75

    for doc_tokens, example, _ in index['docs']:
        doc_len = len(doc_tokens)
        # Настоящий BM25 с IDF
        bm25 = 0.0
        for token in query_tokens:
            if token not in doc_tokens:
                continue
            # TF=1 (binary, т.к. doc_tokens = set)
            tf = 1
            # IDF = log((N - df + 0.5) / (df + 0.5) + 1)
            idf = math.log((N - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5) + 1)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
            bm25 += idf * numerator / denominator

        # Бонус: чем больше keywords совпало, тем выше
        keywords = example.get('keywords', [])
        keyword_bonus = sum(3 for kw in keywords if kw.lower() in user_request.lower())

        # Partial matching бонус: если токен запроса частично совпадает с токеном документа
        # (решает проблему "матрицу" vs "матрица", "создай" vs "создание")
        partial_bonus = 0.0
        for qt in query_tokens:
            if len(qt) < 3:
                continue
            for dt in doc_tokens:
                if qt == dt:
                    continue  # уже учтено в BM25
                # Один токен содержит другой как подстроку
                if qt in dt or dt in qt:
                    partial_bonus += 0.5  # небольшой бонус за partial match
                # Для русских слов: общий корень (первые len-1 символов)
                elif len(qt) >= 4 and len(dt) >= 4:
                    common = min(len(qt), len(dt)) - 1
                    if qt[:common] == dt[:common]:
                        partial_bonus += 0.3  # бонус за общий корень

        total_score = bm25 + keyword_bonus + partial_bonus

        if total_score > 0:
            examples.append((total_score, example))

    # Сортировка
    examples.sort(key=lambda x: x[0], reverse=True)

    # Порог: отбрасываем примеры с очень низким score
    min_score = 1.0  # снижено с 1.5 для partial matching
    top_examples = [(s, e) for s, e in examples if s >= min_score][:top_k]

    if not top_examples:
        return ""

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
    if 'wf.vars' not in code and 'wf.initVariables' not in code:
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
    if re.search(r'\$\.[a-zA-Z]', code):
        errors.append("JsonPath ($.pattern) is not allowed. Use direct access: wf.vars.data.key")

    # Проверка 5: Запрещённые конструкции — РАСШИРЕННЫЙ СПИСОК
    dangerous_patterns = [
        (r'os\.execute', 'os.execute'),
        (r'io\.popen', 'io.popen'),
        (r'loadstring', 'loadstring'),
        (r'os\.remove', 'os.remove'),
        (r'os\.rename', 'os.rename'),
        (r'io\.open', 'io.open'),
        (r'io\.input', 'io.input'),
        (r'io\.output', 'io.output'),
        (r'\brequire\b', 'require'),
        (r'\bdofile\b', 'dofile'),
        (r'\bdebug\b', 'debug library'),
        (r'os\.setlocale', 'os.setlocale'),
        (r'os\.tmpname', 'os.tmpname'),
        (r'package\.', 'package library'),
    ]

    for pattern, name in dangerous_patterns:
        if re.search(pattern, code):
            errors.append(f"Dangerous: {name} is not allowed in sandbox")

    # Проверка 6: Попытка обойти sandbox (переопределение блокировок)
    bypass_patterns = [
        r'os\s*\.\s*execute\s*=\s*',    # os.execute = ...
        r'io\s*\.\s*open\s*=\s*',       # io.open = ...
        r'loadstring\s*=\s*',            # loadstring = ...
        r'_G\s*\[',                      # _G[...] — доступ к globals
        r'getfenv',                      # getfenv
        r'setfenv',                      # setfenv
        r'rawset\s*\(\s*_G',            # rawset(_G, ...)
    ]

    for pattern in bypass_patterns:
        if re.search(pattern, code):
            errors.append(f"Sandbox bypass attempt detected")

    return {
        'errors': errors,
        'warnings': warnings
    }



def execute_lua_code(code: str, context_json: Dict[str, Any]) -> dict:
    """Выполняет Lua код в sandbox с подстановкой wf.vars из context_json.

    Sandbox:
    - Блокирует os.execute, os.remove, io.open, io.popen, require, loadstring, debug
    - Ограничивает CPU timeout (10s)
    - Перезаписывает dangerous globals на nil

    Args:
        code: Lua код для выполнения
        context_json: {"wf": {"vars": {...}}} или {"wf": {"initVariables": {...}}}

    Returns:
        {"success": bool, "output": str, "error": str|None, "exit_code": int}
    """
    import subprocess
    import tempfile

    if code is None or not code.strip():
        return {"success": False, "output": "", "error": "Empty code", "exit_code": 1}

    lua_cmd = _find_lua_executable()
    if lua_cmd is None:
        return {"success": False, "output": "", "error": "Lua not installed", "exit_code": -1}

    # Строим Lua-обёртку, которая подставляет wf.vars и вызывает код
    # Кодируем context_json в Lua-таблицу
    try:
        # Извлекаем содержимое wf и присваиваем переменной wf
        wf_data = context_json.get("wf", context_json)
        ctx_lua = _json_to_lua(wf_data)
        # Оборачиваем в присваивание wf = ...
        ctx_lua_wrapped = f"wf = {ctx_lua}"
    except Exception as e:
        return {"success": False, "output": "", "error": f"Context encoding error: {e}", "exit_code": -1}

    # Sandbox: блокируем опасные функции ПЕРЕД выполнением пользовательского кода
    # ВАЖНО: os.exit сохраняем ДО блокировки, иначе не сможем выйти с кодом ошибки
    sandbox_setup = """
-- === SANDBOX: Block dangerous functions ===
local _os_exit = os.exit
-- os module
os.execute = nil
os.remove = nil
os.rename = nil
os.setlocale = nil
os.tmpname = nil
-- io module
io.open = nil
io.popen = nil
io.input = nil
io.output = nil
-- package/require
package = nil
require = nil
-- debug
debug = nil
-- loadstring/loadfile restricted
loadstring = nil
-- dofile
dofile = nil
-- ==========================================

-- === bit32 library (Lua 5.2+) polyfill ===
-- Реализует все стандартные функции: band, bor, bxor, bnot, lshift, rshift, arshift,
-- lrotate, rrotate, extract, replace, btest, tonumber, tostring
bit32 = {}

-- Вспомогательная: нормализация к 32-bit unsigned
local function tobit32(x)
    return x % 4294967296
end

-- band(a, b) — побитовое AND
function bit32.band(a, b)
    a, b = tobit32(a or 0), tobit32(b or 0)
    local r = 0
    for i = 0, 31 do
        local bit = 2^i
        if (a % 2 == 1) and (b % 2 == 1) then
            r = r + bit
        end
        a = math.floor(a / 2)
        b = math.floor(b / 2)
    end
    return r
end

-- bor(a, b) — побитовое OR
function bit32.bor(a, b)
    a, b = tobit32(a or 0), tobit32(b or 0)
    local r = 0
    for i = 0, 31 do
        if (a % 2 == 1) or (b % 2 == 1) then
            r = r + 2^i
        end
        a = math.floor(a / 2)
        b = math.floor(b / 2)
    end
    return r
end

-- bxor(a, b) — побитовое XOR
function bit32.bxor(a, b)
    a, b = tobit32(a or 0), tobit32(b or 0)
    local r = 0
    for i = 0, 31 do
        if (a % 2 == 1) ~= (b % 2 == 1) then
            r = r + 2^i
        end
        a = math.floor(a / 2)
        b = math.floor(b / 2)
    end
    return r
end

-- bnot(a) — побитовое NOT (32-bit)
function bit32.bnot(a)
    a = tobit32(a or 0)
    return tobit32(4294967295 - a)
end

-- lshift(a, n) — логический сдвиг влево
function bit32.lshift(a, n)
    a = tobit32(a or 0)
    n = n or 0
    if n < 0 then return bit32.rshift(a, -n) end
    if n >= 32 then return 0 end
    return tobit32(a * 2^n)
end

-- rshift(a, n) — логический сдвиг вправо (без знака)
function bit32.rshift(a, n)
    a = tobit32(a or 0)
    n = n or 0
    if n < 0 then return bit32.lshift(a, -n) end
    if n >= 32 then return 0 end
    return math.floor(a / 2^n)
end

-- arshift(a, n) — арифметический сдвиг вправо (со знаком)
function bit32.arshift(a, n)
    a = tobit32(a or 0)
    n = n or 0
    if n < 0 then return bit32.lshift(a, -n) end
    if n >= 32 then
        -- Sign extension: если старший бит = 1, то заполняем единицами
        if a >= 2147483648 then return 4294967295 else return 0 end
    end
    local result = math.floor(a / 2^n)
    -- Если старший бит был 1, добавляем старшие биты
    if a >= 2147483648 then
        result = result + (4294967296 - 2^(32 - n))
    end
    return tobit32(result)
end

-- lrotate(a, n) — циклический сдвиг влево
function bit32.lrotate(a, n)
    a = tobit32(a or 0)
    n = (n or 0) % 32
    local left = bit32.lshift(a, n)
    local right = bit32.rshift(a, 32 - n)
    return tobit32(left + right)
end

-- rrotate(a, n) — циклический сдвиг вправо
function bit32.rrotate(a, n)
    a = tobit32(a or 0)
    n = (n or 0) % 32
    local left = bit32.lshift(a, 32 - n)
    local right = bit32.rshift(a, n)
    return tobit32(left + right)
end

-- btest(...) — true если band(...) ~= 0
function bit32.btest(...)
    local args = {...}
    if #args == 0 then return false end
    local r = args[1]
    for i = 2, #args do
        r = bit32.band(r, args[i])
    end
    return r ~= 0
end

-- extract(a, field, width) — извлечь биты
function bit32.extract(a, field, width)
    a = tobit32(a or 0)
    field = field or 0
    width = width or 1
    if field < 0 or field > 31 or width < 1 or width > 32 or field + width > 32 then
        return nil
    end
    return bit32.rshift(a, field) % (2^width)
end

-- replace(a, v, field, width) — заменить биты
function bit32.replace(a, v, field, width)
    a = tobit32(a or 0)
    v = tobit32(v or 0)
    field = field or 0
    width = width or 1
    if field < 0 or field > 31 or width < 1 or width > 32 or field + width > 32 then
        return nil
    end
    local mask = (2^width - 1) * 2^field
    a = a - bit32.band(a, mask)  -- очистить биты
    v = bit32.band(v, 2^width - 1) * 2^field  -- вставить новые
    return tobit32(a + v)
end

-- tonumber(s) — строка в число (binary, hex)
function bit32.tonumber(s)
    if type(s) == "number" then return tobit32(s) end
    if type(s) ~= "string" then return nil end
    -- 0x prefix
    if s:match("^0x") or s:match("^0X") then
        return tobit32(tonumber(s:sub(3), 16) or 0)
    end
    return tobit32(tonumber(s) or 0)
end

-- tostring(a, base) — число в строку
function bit32.tostring(a, base)
    a = tobit32(a or 0)
    base = base or 10
    if base == 16 then
        return string.format("%x", a)
    elseif base == 2 then
        local bits = {}
        for i = 31, 0, -1 do
            table.insert(bits, bit32.band(a, 2^i) ~= 0 and "1" or "0")
        end
        return table.concat(bits)
    else
        return tostring(a)
    end
end
-- ==========================================

-- === MOCK: _utils API (LowCode platform provides this) ===
-- Универсальный мок через metatable: ЛЮБОЙ вызов _utils.array.* будет работать

local function arr_new() return {} end
local function arr_mark(arr) return arr or {} end
local function arr_concat(a, b)
    local r = {}
    if a then for _,v in ipairs(a) do table.insert(r,v) end end
    if b then for _,v in ipairs(b) do table.insert(r,v) end end
    return r
end
local function arr_map(arr, fn)
    local r = {}
    if arr then for i,v in ipairs(arr) do local ok,x=pcall(fn,v,i) table.insert(r,ok and x or v) end end
    return r
end
local function arr_filter(arr, fn)
    local r = {}
    if arr then for i,v in ipairs(arr) do local ok,x=pcall(fn,v,i) if ok and x then table.insert(r,v) end end end
    return r
end
local function arr_sum(arr)
    local s=0
    if arr then for _,v in ipairs(arr) do s=s+(v or 0) end end
    return s
end
local function arr_reduce(arr, fn, init)
    local acc = init or 0
    if arr then for i,v in ipairs(arr) do local ok,x=pcall(fn,acc,v,i) acc=ok and x or acc end end
    return acc
end
local function arr_sort(arr, cmp)
    if arr then table.sort(arr, cmp) end
    return arr or {}
end
local function arr_reverse(arr)
    local r = {}
    if arr then for i=#arr,1,-1 do table.insert(r, arr[i]) end end
    return r
end
local function arr_find(arr, fn)
    if arr then for i,v in ipairs(arr) do local ok,x=pcall(fn,v,i) if ok and x then return v end end end
    return nil
end
local function arr_length(arr)
    return arr and #arr or 0
end

-- Методы которые мы знаем
local _methods = {
    new = arr_new,
    markAsArray = arr_mark,
    concat = arr_concat,
    map = arr_map,
    filter = arr_filter,
    sum = arr_sum,
    reduce = arr_reduce,
    sort = arr_sort,
    reverse = arr_reverse,
    find = arr_find,
    length = arr_length,
}

-- Универсальный __index: если метод не найден — возвращаем no-op
local arrayMT = {
    __index = function(t, key)
        if _methods[key] then return _methods[key] end
        -- Unknown method: no-op, не упадёт
        return function(...) return select(2, ...) or {} end
    end
}

_utils = {}
_utils.array = setmetatable({}, arrayMT)

-- string.trim — может не быть в стандартном Lua 5.5
if not string.trim then
    function string.trim(s)
        return (s:gsub("^%s*(.-)%s*$", "%1"))
    end
end
-- ==========================================
"""

    # Оборачиваем код: подставляем wf, ловим результат
    wrapper = f"""{sandbox_setup}
-- Setup wf context
{ctx_lua_wrapped}

-- Wrap execution to catch return
local ok, result = pcall(function()
    {code}
end)

if not ok then
    print("EXEC_ERROR: " .. tostring(result))
    _os_exit(1)
end

if result ~= nil then
    -- Convert result to string for capture
    local function result_to_string(val)
        local seen = {{}}  -- track visited tables for cycle detection
        local function to_str(v, depth)
            if v == nil then
                return "nil"
            elseif type(v) == "boolean" then
                return v and "true" or "false"
            elseif type(v) == "number" then
                return tostring(v)
            elseif type(v) == "string" then
                return v
            elseif type(v) == "function" then
                return "<function>"
            elseif type(v) == "thread" then
                return "<thread>"
            elseif type(v) == "userdata" then
                return "<userdata>"
            elseif type(v) == "table" then
                if seen[v] then
                    return "<circular>"
                end
                seen[v] = true
                if depth > 5 then
                    return "{...}"  -- limit depth
                end
                -- Check if array-like
                local is_array = true
                local count = 0
                for k in pairs(v) do
                    if type(k) ~= "number" or math.floor(k) ~= k or k < 1 then
                        is_array = false
                    end
                    count = count + 1
                end
                if is_array and count > 0 then
                    local items = {{}}
                    for i = 1, count do
                        table.insert(items, to_str(v[i], depth + 1))
                    end
                    return "[" .. table.concat(items, ", ") .. "]"
                elseif count == 0 then
                    return "{{}}"
                else
                    local items = {{}}
                    for k, val in pairs(v) do
                        local ks = type(k) == "string" and k or tostring(k)
                        table.insert(items, ks .. "=" .. to_str(val, depth + 1))
                    end
                    return "{{" .. table.concat(items, ", ") .. "}}"
                end
            else
                return tostring(v)
            end
        end
        return to_str(val, 0)
    end
    print(result_to_string(result))
end
"""

    try:
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.lua', delete=False, encoding='utf-8'
        ) as f:
            f.write(wrapper)
            temp_path = f.name

        result = subprocess.run(
            [lua_cmd, temp_path],
            capture_output=True,
            text=True,
            timeout=10
        )

        return {
            "success": result.returncode == 0,
            "output": result.stdout.strip(),
            "error": result.stderr.strip() if result.stderr else None,
            "exit_code": result.returncode
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "output": "", "error": "Execution timeout (10s) — infinite loop detected", "exit_code": -1}
    except Exception as e:
        return {"success": False, "output": "", "error": str(e), "exit_code": -1}
    finally:
        try:
            os.unlink(temp_path)
        except:
            pass


def _json_to_lua(obj: Any) -> str:
    """Преобразует Python dict в Lua-код для создания таблицы."""
    if obj is None:
        return "nil"
    elif isinstance(obj, bool):
        return "true" if obj else "false"
    elif isinstance(obj, (int, float)):
        return str(obj)
    elif isinstance(obj, str):
        # Экранируем спецсимволы
        escaped = obj.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r')
        return f'"{escaped}"'
    elif isinstance(obj, list):
        items = [_json_to_lua(item) for item in obj]
        return "{{{}}}".format(", ".join(items))
    elif isinstance(obj, dict):
        items = []
        for k, v in obj.items():
            key_str = _json_to_lua(k)
            val_str = _json_to_lua(v)
            items.append(f"[{key_str}] = {val_str}")
        return "{{{}}}".format(", ".join(items))
    else:
        return "nil"
