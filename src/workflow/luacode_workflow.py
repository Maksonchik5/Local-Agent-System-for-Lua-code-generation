"""
Lua Code Generation Workflow на базе LangGraph.
"""

import json
from typing import TypedDict, List, Dict, Any, NotRequired
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage

from src.get_model import get_chat_model
from src.workflow.utils import (
    extract_json_from_response,
    clean_lua_code,
    retrieve_examples,
    validate_lua_syntax,
    validate_lua_patterns,
    calculate_validation_score,
)


# ============================================================
# State
# ============================================================

class LuaWorkflowState(TypedDict):
    # Входные данные
    user_request: str
    context_json: NotRequired[Dict[str, Any]]

    # Анализ запроса
    clarifier_result: NotRequired[str]
    needs_clarification: NotRequired[bool]
    task_type: NotRequired[str]
    keywords: NotRequired[List[str]]
    retrieved_examples: NotRequired[str]

    # Генерация кода
    generated_code: NotRequired[str]
    code_format: NotRequired[str]

    # Валидация
    syntax_check_result: NotRequired[Dict[str, Any]]
    validation_errors: NotRequired[List[str]]
    validation_warnings: NotRequired[List[str]]
    validation_score: NotRequired[int]
    is_valid: bool

    # Улучшение кода
    refinement_feedback: NotRequired[str]
    refined_code: NotRequired[str]

    # Контроль
    retry_count: int
    max_retries: int
    error: NotRequired[str]

    # Результат
    final_code: NotRequired[str]
    final_response: NotRequired[str]
    iterations_log: NotRequired[List[str]]


# ============================================================
# Nodes
# ============================================================

def clarify_request_node(state: LuaWorkflowState) -> dict:
    """Node 1: Анализ полноты запроса и определение типа задачи."""
    user_request = state['user_request']
    context_json = state.get('context_json', {})

    system_prompt = """Ты аналитик запросов для генерации Lua-кода.
Проанализируй запрос и определи:
1. Тип задачи:
   - array_operations (работа с массивами)
   - time_conversion (преобразование времени)
   - data_filtering (фильтрация данных)
   - variable_manipulation (манипуляция переменными)
   - type_checking (проверка типов)
   - code_extension (дополнение кода)
   - other (другое)
2. Ключевые слова для поиска примеров

Верни СТРОГО JSON, без объяснений:
{"needs_clarification": false, "task_type": "array_operations", "keywords": ["массив", "last"], "has_context": true}"""

    user_prompt = f"""Запрос пользователя: {user_request}
Контекст JSON: {json.dumps(context_json, ensure_ascii=False) if context_json else "Не предоставлен"}"""

    llm = get_chat_model(backend="openrouter", temperature=0.0)
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    try:
        result = json.loads(extract_json_from_response(response.content))
    except json.JSONDecodeError:
        result = {
            "needs_clarification": False,
            "task_type": "other",
            "keywords": [],
            "has_context": bool(context_json)
        }

    return {
        "clarifier_result": json.dumps(result, ensure_ascii=False),
        "needs_clarification": result.get("needs_clarification", False),
        "task_type": result.get("task_type", "other"),
        "keywords": result.get("keywords", []),
    }


def retrieve_examples_node(state: LuaWorkflowState) -> dict:
    """Node 2: Поиск релевантных примеров в базе знаний."""
    task_type = state.get('task_type', 'other')
    keywords = state.get('keywords', [])

    examples = retrieve_examples(task_type, keywords, top_k=2)

    return {
        "retrieved_examples": examples
    }


def generate_code_node(state: LuaWorkflowState) -> dict:
    """Node 3: Генерация Lua-кода через LLM."""
    user_request = state['user_request']
    context_json = state.get('context_json', {})
    retrieved_examples = state.get('retrieved_examples', '')

    context_str = json.dumps(context_json, ensure_ascii=False) if context_json else "{}"

    system_prompt = f"""Ты генерируешь Lua-код для LowCode платформы.

ПРАВИЛА:
1. Lua 5.5, переменные в wf.vars, входные данные в wf.initVariables
2. Запрещён JsonPath — только прямое обращение к данным
3. Для массивов: _utils.array.new() и _utils.array.markAsArray(arr)
4. Разрешены: if/then/else, while/do/end, for/do/end, repeat/until
5. Ответ — СТРОГО JSON, где каждое значение — строка в формате lua{{...код...}}lua

ПРИМЕР ПРАВИЛЬНОГО ОТВЕТА:
Запрос: "Из полученного списка email получи последний"
Контекст: {{"wf": {{"vars": {{"emails": ["a@b.com", "c@d.com"]}}}}}}
Ответ: {{"lastEmail": "lua{{return wf.vars.emails[#wf.vars.emails]}}lua"}}

Верни ТОЛЬКО JSON, без объяснений и markdown."""

    user_prompt = f"""Запрос: {user_request}
Контекст: {context_str}

Ответ:"""

    llm = get_chat_model(
        backend="openrouter",
        temperature=0.1,
        num_predict=256,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    raw_response = response.content
    json_str = extract_json_from_response(raw_response)

    try:
        code_dict = json.loads(json_str)
        # Извлекаем Lua код из значений
        lua_codes = []
        for key, value in code_dict.items():
            if isinstance(value, str):
                cleaned = clean_lua_code(value)
                lua_codes.append(cleaned)

        generated_code = '\n'.join(lua_codes) if lua_codes else raw_response
    except json.JSONDecodeError:
        generated_code = clean_lua_code(raw_response)

    return {
        "generated_code": generated_code,
        "code_format": f"lua{{{generated_code}}}lua",
    }


def validate_code_node(state: LuaWorkflowState) -> dict:
    """Node 4: Валидация Lua-кода."""
    generated_code = state.get('generated_code', '')
    user_request = state['user_request']

    # Синтаксическая проверка
    syntax_result = validate_lua_syntax(generated_code)

    # Проверка паттернов
    pattern_result = validate_lua_patterns(generated_code, user_request)

    # Объединение ошибок
    all_errors = []
    if syntax_result.get('error'):
        all_errors.append(f"Syntax: {syntax_result['error']}")
    all_errors.extend(pattern_result['errors'])

    all_warnings = pattern_result['warnings']
    if syntax_result.get('warning'):
        all_warnings.append(syntax_result['warning'])

    score = calculate_validation_score(all_errors, all_warnings)
    is_valid = len(all_errors) == 0

    return {
        "syntax_check_result": syntax_result,
        "validation_errors": all_errors,
        "validation_warnings": all_warnings,
        "validation_score": score,
        "is_valid": is_valid,
    }


def refine_code_node(state: LuaWorkflowState) -> dict:
    """Node 5: Исправление ошибок на основе feedback."""
    generated_code = state.get('generated_code', '')
    validation_errors = state.get('validation_errors', [])
    user_request = state['user_request']
    context_json = state.get('context_json', {})

    system_prompt = """Ты - эксперт по Lua 5.5 для LowCode платформы.
Исправь код, учитывая ошибки. Верни результат в формате JSON lua{...}lua.
ТОЛЬКО код, без объяснений:"""

    user_prompt = f"""Исходный код:
{generated_code}

Найденные ошибки:
{chr(10).join(f'- {e}' for e in validation_errors)}

Исходный запрос: {user_request}
Контекст: {json.dumps(context_json, ensure_ascii=False) if context_json else "{}"}

Исправленный код:"""

    llm = get_chat_model(backend="openrouter")
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    refined_code = clean_lua_code(response.content)

    return {
        "refined_code": refined_code,
        "generated_code": refined_code,  # Заменяем для следующей валидации
    }


def format_response_node(state: LuaWorkflowState) -> dict:
    """Node 6: Форматирование финального ответа."""
    final_code = state.get('refined_code') or state.get('generated_code', '')
    iterations = state.get('retry_count', 0)

    response_lines = [
        "**Генерация кода завершена.**",
        "",
        "**Lua-код:**",
        "```lua",
        final_code,
        "```",
    ]

    if iterations > 0:
        response_lines.append("")
        response_lines.append(f"**Количество итераций:** {iterations}")

    if state.get('validation_errors'):
        response_lines.append("")
        response_lines.append("**Ошибки (исправлены):**")
        for err in state['validation_errors']:
            response_lines.append(f"- {err}")

    if state.get('validation_score') is not None:
        response_lines.append("")
        response_lines.append(f"**Оценка качества:** {state['validation_score']}/100")

    return {
        "final_code": final_code,
        "final_response": '\n'.join(response_lines),
    }


def retry_with_increment(state: LuaWorkflowState) -> dict:
    """Увеличение счетчика retry и очистка предыдущих результатов."""
    return {
        "retry_count": state.get('retry_count', 0) + 1,
        "generated_code": None,
        "validation_errors": None,
        "is_valid": False,
    }


# ============================================================
# Conditional Edges
# ============================================================

def should_refine_or_finish(state: LuaWorkflowState) -> str:
    """Решение: улучшать код или завершить."""
    if state.get('is_valid', False):
        return "finish"

    retry_count = state.get('retry_count', 0)
    max_retries = state.get('max_retries', 2)

    if retry_count < max_retries:
        return "refine"

    return "finish"


def should_retry_or_finish(state: LuaWorkflowState) -> str:
    """Решение: повторить генерацию или завершить."""
    if state.get('is_valid', False):
        return "finish"

    retry_count = state.get('retry_count', 0)
    max_retries = state.get('max_retries', 2)

    if retry_count < max_retries:
        return "retry"

    return "finish"


# ============================================================
# Graph Assembly
# ============================================================

def create_lua_workflow_graph() -> StateGraph:
    """Создание графа workflow."""
    workflow = StateGraph(LuaWorkflowState)

    # Nodes
    workflow.add_node("clarify", clarify_request_node)
    workflow.add_node("retrieve", retrieve_examples_node)
    workflow.add_node("generate", generate_code_node)
    workflow.add_node("validate", validate_code_node)
    workflow.add_node("refine", refine_code_node)
    workflow.add_node("format", format_response_node)
    workflow.add_node("retry_increment", retry_with_increment)

    # Edges
    workflow.set_entry_point("clarify")
    workflow.add_edge("clarify", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "validate")

    # Conditional: validate → refine or finish
    workflow.add_conditional_edges(
        "validate",
        should_refine_or_finish,
        {
            "refine": "refine",
            "finish": "format"
        }
    )

    # Refine → validate (повторная валидация)
    workflow.add_edge("refine", "validate")

    # Format → END
    workflow.add_edge("format", END)

    return workflow.compile()


# ============================================================
# Main Entry Point
# ============================================================

def run_lua_workflow(
    user_request: str,
    context_json: Dict[str, Any] = None,
    max_retries: int = 2,
) -> dict:
    """Запуск полного workflow генерации Lua-кода."""
    import json as json_module

    graph = create_lua_workflow_graph()

    initial_state = {
        "user_request": user_request,
        "context_json": context_json or {},
        "retry_count": 0,
        "max_retries": max_retries,
        "is_valid": False,
    }

    final_state = graph.invoke(initial_state)

    print(f"Workflow completed. Valid: {final_state.get('is_valid', False)}")
    print(f"Retry count: {final_state.get('retry_count', 0)}")
    print(f"Final code: {final_state.get('final_code', 'N/A')}")

    return final_state
