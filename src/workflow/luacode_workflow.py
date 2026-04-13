"""
Lua Code Generation Workflow (Hackathon Edition)
Architecture: Direct Generation → Self-Correction Loop → Fallback Clarification (Last Resort)
"""

import json
import re
from typing import TypedDict, List, Dict, Any, NotRequired, Literal
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage

from src.get_model import get_chat_model
from src.workflow.utils import (
    clean_lua_code,
    retrieve_examples,
    validate_lua_syntax,
    validate_lua_patterns,
    execute_lua_code,
)


# ============================================================
# State
# ============================================================

class LuaWorkflowState(TypedDict):
    user_request: str
    context_json: NotRequired[Dict[str, Any]]
    
    retrieved_examples: NotRequired[str]
    generated_code: NotRequired[str]
    
    validation_errors: NotRequired[List[str]]
    is_valid: bool
    
    retry_count: int
    max_retries: int
    iterations_log: NotRequired[List[Dict[str, Any]]]
    
    final_code: NotRequired[str]
    
    # Clarifier state
    clarification_needed: NotRequired[bool]
    clarification_question: NotRequired[str]
    
    # Metrics
    generation_time_ms: NotRequired[float]
    validation_score: NotRequired[int]

    # Test execution
    test_output: NotRequired[str]
    test_success: NotRequired[bool]
    test_error: NotRequired[str]

    # Semantic check
    semantic_valid: NotRequired[bool]
    semantic_feedback: NotRequired[str]


# ============================================================
# Nodes
# ============================================================

def parse_input_node(state: LuaWorkflowState) -> dict:
    """Node 1: Extract JSON context if embedded in request. Keep request clean.

    Поддерживает вложенный JSON с любой глубиной {{"wf": {"vars": {...}}}}
    """
    user_request = state['user_request'].strip()
    context_json = state.get('context_json', {}) or {}

    # Ищем JSON содержащий "wf" или "initVariables" — с вложенными скобками
    # Сначала находим начало { после "wf" или "initVariables"
    for pattern_str in ['"wf"', '"initVariables"']:
        idx = user_request.find(pattern_str)
        if idx == -1:
            continue
        # Ищем ближайший { до или после pattern_str
        brace_start = user_request.rfind('{', 0, idx + len(pattern_str))
        if brace_start == -1:
            brace_start = user_request.find('{', idx)
        if brace_start == -1:
            continue
        # Парсим вложенный JSON считая скобки
        depth = 0
        in_string = False
        escape = False
        json_end = -1
        for i in range(brace_start, len(user_request)):
            ch = user_request[i]
            if escape:
                escape = False
                continue
            if ch == '\\':
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    json_end = i + 1
                    break

        if json_end > brace_start:
            text_part = user_request[:brace_start].strip()
            json_str = user_request[brace_start:json_end]
            try:
                parsed = json.loads(json_str)
                context_json = parsed
                user_request = text_part
                break  # нашли JSON, выходим
            except json.JSONDecodeError:
                continue

    log = [{"step": "parse", "request_len": len(user_request), "has_context": bool(context_json)}]
    return {
        "user_request": user_request,
        "context_json": context_json,
        "iterations_log": log,
        "clarification_needed": False,
        "clarification_question": "",
    }


def clarify_request_node(state: LuaWorkflowState) -> dict:
    """Node 2: LLM analyzes if the request is clear enough or needs clarification.
    
    Two-step approach:
    1. Model decides YES/NO + reasoning + optional question
    2. If user previously answered — merge and proceed
    
    This avoids hardcoded rules; the model uses its understanding of Lua
    code generation to judge if the request is actionable.
    """
    user_request = state['user_request']
    context_json = state.get('context_json', {}) or {}

    # Ask model to decide if clarification is needed
    system_prompt = """You evaluate code generation requests for clarity.
Decide if the request is clear enough to generate correct Lua code, or if you need to ask the user ONE clarifying question.

A request is CLEAR if you understand:
- What operation to perform
- What data/variables are involved (or can use reasonable defaults)
- What the expected output should look like

IMPORTANT: The question field must be in RUSSIAN language.

Output STRICT JSON:
{"needs_clarification": true/false, "question": "ваш вопрос на русском или пустая строка", "reasoning": "why"}

Rules:
- needs_clarification: boolean
- question: RUSSIAN language, max 15 words, end with '?', only if needs_clarification=true
- reasoning: one short sentence (English)"""

    context_info = f"\nAvailable context (JSON): {json.dumps(context_json, ensure_ascii=False)[:300]}"

    user_prompt = f"Request: {user_request}{context_info}\n\nEvaluate:"

    llm = get_chat_model(temperature=0.2)
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    # Parse JSON decision
    try:
        content = response.content.strip()
        # Extract JSON block if wrapped
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            decision = json.loads(json_match.group(0))
        else:
            decision = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        # Fallback: proceed without clarification
        decision = {"needs_clarification": False, "question": "", "reasoning": "parse error, proceeding"}

    needs = decision.get("needs_clarification", False)
    question = decision.get("question", "")
    final_question = f"{question}(Верните полную формулировку запроса)"

    log = state.get('iterations_log', []) + [
        {"step": "clarify", "decision": "ask" if needs else "clear", "question": question, "reasoning": decision.get("reasoning", "")}
    ]

    return {
        "clarification_needed": needs,
        "clarification_question": final_question if needs else "",
        "iterations_log": log,
    }


def retrieve_examples_node(state: LuaWorkflowState) -> dict:
    """Node 3: Fetch top-3 relevant examples using BM25 + keyword scoring."""
    examples = retrieve_examples(state['user_request'], top_k=3)
    log = state.get('iterations_log', []) + [{"step": "retrieve", "found": bool(examples)}]
    return {"retrieved_examples": examples, "iterations_log": log}


def generate_code_node(state: LuaWorkflowState) -> dict:
    """Node 4: Generate code. Strict Lua 5.5 for LowCode platform."""
    user_request = state['user_request']
    context_json = state.get('context_json', {})
    retrieved_examples = state.get('retrieved_examples', '')

    # Build context string — pass wf structure as-is
    context_str = ""
    if context_json:
        if 'wf' in context_json:
            wf = context_json['wf']
            if 'vars' in wf and wf['vars']:
                context_str = f'\nContext: {json.dumps(context_json, ensure_ascii=False)}'
            elif 'initVariables' in wf and wf['initVariables']:
                context_str = f'\nContext: {json.dumps(context_json, ensure_ascii=False)}'
        else:
            context_str = f'\nContext: {json.dumps(context_json, ensure_ascii=False)}'

    # Analyze context for nil/null values — warn model about ipairs danger
    nil_warning = _check_for_nil_in_context(context_json)

    # Build examples block from retrieved examples
    examples_block = ""
    if retrieved_examples:
        code_matches = re.findall(r'```lua\s*\n(.*?)\n```', retrieved_examples, re.DOTALL | re.IGNORECASE)
        if code_matches:
            examples_block = "\n\nExamples:\n" + retrieved_examples
        else:
            examples_block = "\n\nReference:\n" + retrieved_examples[:300]

    # Analyze context for nil/null values — warn model about ipairs danger
    has_nil = _check_for_nil_in_context(context_json)

    # Additional nil warning if context data actually contains nil/None
    nil_hint = ""
    if has_nil:
        nil_hint = (
            "\n\n⚠️ CRITICAL: Input data contains NULL/None values in arrays."
            "\nipairs() STOPS at the first nil — elements after nil will be LOST."
            "\n  WRONG: for _, tag in ipairs(tags) do ... end  -- stops at nil, misses 'vip'!"
            "\n  RIGHT: for i = 1, #tags do local tag = tags[i]; if tag ~= nil and type(tag) == 'string' then ... end end"
        )

    system_prompt = """You are a Lua 5.5 expert for a LowCode workflow platform.
Generate ONLY raw, executable Lua code based on the task.

RULES:
1. Access variables directly: wf.vars.variableName or wf.initVariables.variableName
2. NO JsonPath (no $.* patterns). Use direct dot notation: wf.vars.data.result
3. For arrays use: _utils.array.new() to create, _utils.array.markAsArray(arr) to mark
4. Always end with: return <result>
5. OUTPUT ONLY pure Lua code. NO markdown fences, NO explanations, NO comments about what you do.
6. Be concise but complete — generate ALL necessary code to solve the task.
7. Handle nil and empty values: use `or` fallbacks, check for nil/empty before operations.
8. NEVER use tonumber() directly on user input — input may contain symbols like "15%", "2 000", etc.

VARIABLE ACCESS PATTERNS:
- Read variable: wf.vars.myVar
- Read input: wf.initVariables.inputName
- Nested access: wf.vars.json.IDOC.ZCDF_HEAD.DATUM
- Array iteration (safe): for i = 1, #arr do local item = arr[i]; ... end
- Array creation: local result = _utils.array.new()  -- NO arguments! Creates empty array
- Then use: table.insert(result, item) to add elements
- Safe access: local val = wf.vars.myVar or default_value

IMPORTANT PRINCIPLES:
- Built-in functions return ITERATORS (like gmatch) — use `for ... in` loops, NOT `#`
- ipairs is OK when array is guaranteed to be nil-free. If input data MAY contain nil/None — use: for i = 1, #arr do local v = arr[i]; if v ~= nil then ... end end
- _utils.array.new() takes NO arguments — it returns empty table. To create array from existing data, just use the variable directly.
  WRONG: return _utils.array.new(existingTable)  — ignores argument, returns {}!
  RIGHT: return existingTable  — or use _utils.array.markAsArray(existingTable); return existingTable
- tonumber("15%") returns nil! Always strip non-numeric chars first using gsub, then convert.
  IMPORTANT: string:gsub returns TWO values (result, count). Wrap gsub in parentheses () to keep only the string!
  WRONG: local n = tonumber(str:gsub("[^0-9.-]", ""))  -- passes count as 2nd arg → base out of range!
  RIGHT: local n = tonumber((str:gsub("[^0-9.-]", ""))) or 0  -- () discard second return value
- Always validate input: check type(), check for nil, check for empty before operations
- Use _utils.array methods when available: new(), markAsArray(), concat(), map(), filter(), sum()

ALGORITHM PATTERNS — use when task requires:
- SLIDING WINDOW (moving average): return ARRAY, one value per window position
  for i = 1, #data - w + 1 do local sum = 0; for j = i, i+w-1 do sum = sum + data[j] end; table.insert(result, sum/w) end
- GROUPING CONSECUTIVE (RLE, run-length): accumulate count, FLUSH on change
  count = 1; for i = 2, #s do if s[i]==s[i-1] then count++ else output s[i-1]..count; count=1 end; end; output last group
- SEARCH (binary, DFS): track visited, use while/recursion with explicit bounds
- DYNAMIC PROGRAMMING: use local dp = {} table, fill iteratively
"""

    user_prompt = f"Task: {user_request}{context_str}{nil_hint}{examples_block}\n\nGenerate Lua code:"

    llm = get_chat_model(temperature=0.15)
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    code = clean_lua_code(response.content)
    log = state.get('iterations_log', []) + [{"step": "generate", "code_len": len(code)}]
    return {"generated_code": code, "iterations_log": log}


def validate_code_node(state: LuaWorkflowState) -> dict:
    """Node 4: Syntax + Pattern validation."""
    code = state.get('generated_code', '') or ''
    if not code.strip():
        return {"validation_errors": ["Empty output"], "is_valid": False}

    syn = validate_lua_syntax(code)
    pat = validate_lua_patterns(code, state['user_request'])

    errors = ([f"Syntax: {syn['error']}"] if syn.get('error') else []) + pat.get('errors', [])
    is_valid = len(errors) == 0

    log = state.get('iterations_log', []) + [{"step": "validate", "valid": is_valid, "errors": len(errors)}]
    return {"validation_errors": errors, "is_valid": is_valid, "iterations_log": log}


def test_execute_node(state: LuaWorkflowState) -> dict:
    """Node 5: Execute generated Lua code with real context data.

    Подставляет wf.vars из context_json, запускает код, захватывает результат.
    """
    code = state.get('generated_code', '') or ''
    context_json = state.get('context_json', {}) or {}

    if not code.strip():
        return {"test_success": False, "test_output": "", "test_error": "Empty code"}

    result = execute_lua_code(code, context_json)

    log = state.get('iterations_log', []) + [
        {
            "step": "test_execute",
            "success": result["success"],
            "output_preview": result["output"][:100] if result["output"] else "",
            "error": result.get("error"),
        }
    ]

    return {
        "test_success": result["success"],
        "test_output": result["output"],
        "test_error": result.get("error"),
        "iterations_log": log,
    }

def refine_code_node(state: LuaWorkflowState) -> dict:
    """Node 7: Fix errors. Full context + user request + examples.

    Ключевые улучшения:
    1. Передаём user_request — LLM понимает задачу
    2. Передаём retrieved_examples — паттерны правильного кода
    3. Передаём test_output — фактический результат выполнения
    4. Передаём context_json — входные данные, чтобы LLM поняла РАЗНИЦУ между
       ожидаемым и фактическим результатом (напр. 25 vs 10)
    5. Чёткие инструкции: НЕ копировать ошибку, ПЕРЕПИСАТЬ код
    6. Берём ошибки из ВСЕХ источников: validation + test_execute + semantic
    """
    code = state['generated_code']
    user_request = state['user_request']
    validation_errors = state.get('validation_errors', []) or []
    semantic_feedback = state.get('semantic_feedback', '') or ''
    retrieved_examples = state.get('retrieved_examples', '')
    context_json = state.get('context_json', {}) or {}
    test_output = state.get('test_output', '') or ''
    test_success = state.get('test_success', True)

    # Collect errors from ALL sources
    all_issues = validation_errors[:]

    # Runtime error — самый важный источник
    if not test_success:
        test_err = state.get('test_error', '') or ''
        exec_error = test_output or test_err
        if exec_error:
            # Clean up Windows paths
            clean_err = re.sub(r'C:\\Users\\[^\\]+\\AppData\\Local\\Temp\\[^\\]+\.lua:\d+:', 'line:', exec_error)
            clean_err = re.sub(r'/tmp/[^/]+\.lua:\d+:', 'line:', clean_err)
            all_issues.append(f"Runtime error: {clean_err.strip()}")
    elif test_output:
        # Код выполнился, но результат может быть неправильным
        # Передаём фактический output чтобы refine увидел разницу
        all_issues.append(f"Actual output: {test_output[:300]}")

    if semantic_feedback:
        all_issues.append(f"Semantic issue: {semantic_feedback}")

    # Clean up error messages — remove Windows paths for clarity
    clean_issues = []
    for e in all_issues[:5]:
        clean_e = re.sub(r'C:\\Users\\[^\\]+\\AppData\\Local\\Temp\\[^\\]+\.lua:\d+:', 'line:', e)
        clean_e = re.sub(r'/tmp/[^/]+\.lua:\d+:', 'line:', clean_e)
        clean_issues.append(f"- {clean_e}")

    # Build examples block
    examples_section = ""
    if retrieved_examples:
        # Extract only the Lua code from examples
        code_blocks = re.findall(r'```lua\s*\n(.*?)\n```', retrieved_examples, re.DOTALL | re.IGNORECASE)
        if code_blocks:
            examples_section = "\n\nReference examples from knowledge base:\n"
            for i, cb in enumerate(code_blocks[:2], 1):
                examples_section += f"\n--- Example {i} ---\n{cb.strip()}\n"

    # Summarize input data for the model
    input_summary = ""
    if context_json:
        input_summary = f"\nINPUT DATA: {json.dumps(context_json, ensure_ascii=False)[:500]}"

    system_prompt = """You are a Lua code repair expert for a LowCode platform.
Your job is to REWRITE the broken code so it correctly solves the user's task.

CRITICAL RULES:
1. OUTPUT ONLY valid Lua code. No markdown, no explanations, no comments.
2. The code MUST start from the beginning — do NOT append anything to the end.
3. Use wf.vars.variableName to access variables.
4. Always end with: return <result>
5. Create arrays with: local result = _utils.array.new()

COMMON ERRORS TO FIX:
- `attempt to get length of a function value`: gmatch returns an ITERATOR, not a table.
  WRONG: local count = #text:gmatch("%w+")
  RIGHT: local count = 0; for _ in text:gmatch("%w+") do count = count + 1 end; return count

- `attempt to index a nil value`: Check if variable exists before accessing nested fields.
  RIGHT: local val = wf.vars.myVar or default_value

- `tonumber("15%") returns nil`: tonumber CANNOT parse strings with % or other non-numeric chars.
  WRONG: local pct = tonumber(wf.vars.discountPercent)  -- "15%" → nil → arithmetic error!
  RIGHT: local raw = wf.vars.discountPercent or "0"
         local pct = tonumber(raw:gsub("[^0-9.\\-]", "")) or 0

- `ipairs stops at first nil`: If array may contain nil values, DO NOT use ipairs.
  WRONG: for _, v in ipairs(arr) do ... end  — stops at first nil!
  RIGHT: for i = 1, #arr do local v = arr[i]; if v ~= nil then ... end end

- `Wrong result for given input`: Compare ACTUAL OUTPUT with what the task expects.
  If input is [10,null,20,"invalid",30,null,40] and output is 10 but expected is 25 —
  the code only processes the first element. Check loop termination.

- Missing return: Always add `return <result>` at the end.

ALGORITHM PATTERNS — if broken code involves these, use correct pattern:
- SLIDING WINDOW: must return ARRAY of results, not single scalar
  for i = 1, #data - w + 1 do local sum = 0; for j = i, i+w-1 do sum = sum + data[j] end; table.insert(result, sum/w) end
- GROUPING (RLE, run-length): accumulate count, FLUSH when item changes, don't output per-char
  count = 1; for i = 2, #s do if s[i]==s[i-1] then count++ else output s[i-1]..count; count=1 end; end

DO NOT:
- Copy the error message into the code
- Add error strings to the output
- Leave the code broken — REWRITE it completely if needed
- Return the same code if it produces wrong output — something MUST change"""

    user_prompt = f"""USER'S TASK: {user_request}
{input_summary}

BROKEN CODE:
```lua
{code}
```

ACTUAL OUTPUT: {test_output if test_success else "(execution failed)"}

ERRORS AND ISSUES:
{chr(10).join(clean_issues) if clean_issues else "(no specific errors)"}{examples_section}

Rewrite the code to correctly solve the user's task. Output ONLY the complete fixed Lua code:"""

    llm = get_chat_model(temperature=0.1)
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    refined = clean_lua_code(response.content)

    # Safety: if refined still contains EXEC_ERROR, mark as failed
    if "EXEC_ERROR" in refined or len(refined) < 5:
        log = state.get('iterations_log', []) + [
            {"step": "refine", "status": "failed", "reason": "refine produced invalid output"}
        ]
        return {"generated_code": code, "iterations_log": log}  # Keep original code

    log = state.get('iterations_log', []) + [
        {"step": "refine", "new_len": len(refined), "errors_addressed": clean_issues}
    ]
    return {"generated_code": refined, "iterations_log": log}


def increment_retry_node(state: LuaWorkflowState) -> dict:
    """Node 7: Safe retry counter."""
    return {"retry_count": state['retry_count'] + 1, "is_valid": False, "validation_errors": None}


def respond_clarify_node(state: LuaWorkflowState) -> dict:
    """Node 8: Respond with clarification question to user.
    Returns just the question text as final_code — API client can detect it's not code."""
    question = state.get('clarification_question', 'Пожалуйста, уточните ваш запрос.')

    log = state.get('iterations_log', []) + [{"step": "respond_clarify", "question": question}]
    return {"final_code": question, "iterations_log": log}


def fallback_clarify_node(state: LuaWorkflowState) -> dict:
    """Node 9 (LAST RESORT): Only triggers if retries exhausted & code still invalid."""
    user_request = state['user_request']

    system_prompt = """The code generation failed after multiple attempts.
Ask ONE precise clarifying question to fix the task.
Output ONLY the question. Max 12 words. End with '?'
IMPORTANT: The question field must be in RUSSIAN language.

"""

    llm = get_chat_model(temperature=0.1)
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=f"Task: {user_request[:100]}")])

    question = re.sub(r'["\'`]*', '', response.content.strip()).split('\n')[0]
    if len(question.split()) > 12:
        question = question[:60].rsplit(' ', 1)[0] + "?"

    # Wrap as valid Lua comment to preserve API contract
    fallback_code = f"{question}. Верните полную формулировку запроса"
    log = state.get('iterations_log', []) + [{"step": "fallback", "question": question}]
    return {"final_code": fallback_code, "iterations_log": log}


def format_response_node(state: LuaWorkflowState) -> dict:
    """Node 10: Contract compliance."""
    code = state.get('final_code') or state.get('generated_code') or ""
    # Final safety strip
    code = re.sub(r'^```(?:lua)?\s*|\s*```$', '', code, flags=re.MULTILINE).strip()
    return {"final_code": code}


# ============================================================
# Routing
# ============================================================

def route_after_clarify(state: LuaWorkflowState) -> Literal["retrieve", "respond"]:
    """After clarify: if needs more info → respond with question, else → retrieve + generate."""
    if state.get('clarification_needed', False):
        return "respond"
    return "retrieve"


def route_after_validate(state: LuaWorkflowState) -> Literal["test_execute", "refine", "fallback"]:
    if state.get('is_valid', False):
        return "test_execute"
    if state['retry_count'] < state['max_retries']:
        return "refine"
    return "fallback"


def route_after_test_execute(state: LuaWorkflowState) -> Literal["format", "refine", "fallback"]:
    """test_execute success → format. Crash → refine or fallback."""
    if state.get('test_success', False):
        return "format"
    if state['retry_count'] < state['max_retries']:
        return "refine"
    return "fallback"


def route_after_semantic(state: LuaWorkflowState) -> Literal["format", "refine", "fallback"]:
    if state.get('semantic_valid', False):
        return "format"
    if state['retry_count'] < state['max_retries']:
        return "refine"
    return "fallback"


# ============================================================
# Graph Assembly
# ============================================================

def create_lua_workflow_graph() -> StateGraph:
    """
    Graph:

    parse → clarify →─┬─→ respond_clarify → END
                      │
                      └─→ retrieve → generate → validate →─┬─→ fallback (syntax error)
                                                           │
                                              is_valid? ───┤
                                                           │
                                            └──→ test_execute →─┬─→ format → END
                                                                │
                                                     success? ───┤
                                                                │
                                                 refine → retry → validate
                                                 fallback ──────┘
    """
    workflow = StateGraph(LuaWorkflowState)

    workflow.add_node("parse", parse_input_node)
    workflow.add_node("clarify", clarify_request_node)
    workflow.add_node("retrieve", retrieve_examples_node)
    workflow.add_node("generate", generate_code_node)
    workflow.add_node("validate", validate_code_node)
    workflow.add_node("test_execute", test_execute_node)
    workflow.add_node("refine", refine_code_node)
    workflow.add_node("retry", increment_retry_node)
    workflow.add_node("respond_clarify", respond_clarify_node)
    workflow.add_node("fallback", fallback_clarify_node)
    workflow.add_node("format", format_response_node)

    workflow.set_entry_point("parse")
    workflow.add_edge("parse", "clarify")

    # After clarify: either respond with question OR proceed to generation
    workflow.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"retrieve": "retrieve", "respond": "respond_clarify"}
    )

    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "validate")

    # After validate: if syntax ok → test_execute, else → refine or fallback
    workflow.add_conditional_edges(
        "validate",
        route_after_validate,
        {"test_execute": "test_execute", "refine": "refine", "fallback": "fallback"}
    )

    # After test_execute: success → format, crash → refine or fallback
    workflow.add_conditional_edges(
        "test_execute",
        route_after_test_execute,
        {"format": "format", "refine": "refine", "fallback": "fallback"}
    )

    workflow.add_edge("refine", "retry")
    workflow.add_edge("retry", "validate")
    workflow.add_edge("respond_clarify", END)
    workflow.add_edge("fallback", "format")
    workflow.add_edge("format", END)

    return workflow.compile()


# ============================================================
# API Entry Point
# ============================================================

def run_lua_workflow(
    user_request: str,
    context_json: Dict[str, Any] = None,
    max_retries: int = 2,
) -> Dict[str, str]:
    """Returns {"code": "..."}. Compatible with OpenAPI spec.
    
    If clarification is needed, code will contain:
    -- CLARIFICATION_REQUESTED: <question>
    The API layer can detect this and return the question to user.
    """
    graph = create_lua_workflow_graph()

    initial_state = {
        "user_request": user_request,
        "context_json": context_json or {},
        "retry_count": 0,
        "max_retries": max_retries,
        "is_valid": False,
    }

    result = graph.invoke(initial_state)
    return {"code": result.get("final_code", "")}


def _check_for_nil_in_context(context_json: dict) -> bool:
    """Рекурсивно проверяет есть ли None/null значения в контексте."""
    if context_json is None:
        return True
    if isinstance(context_json, dict):
        return any(_check_for_nil_in_context(v) for v in context_json.values())
    if isinstance(context_json, list):
        return any(_check_for_nil_in_context(v) for v in context_json)
    return False