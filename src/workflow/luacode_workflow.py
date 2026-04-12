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
    calculate_validation_score,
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
    clarification_answer: NotRequired[str]
    
    # Metrics
    generation_time_ms: NotRequired[float]
    validation_score: NotRequired[int]


# ============================================================
# Nodes
# ============================================================

def parse_input_node(state: LuaWorkflowState) -> dict:
    """Node 1: Extract JSON context if embedded in request. Keep request clean."""
    user_request = state['user_request'].strip()
    context_json = state.get('context_json', {}) or {}

    # Безопасный парсинг вложенного JSON
    json_match = re.search(r'\{[^{}]*(?:"wf"|"initVariables")[^{}]*\}', user_request, re.DOTALL)
    if json_match:
        text_part = user_request[:json_match.start()].strip()
        if text_part:
            user_request = text_part
        try:
            parsed = json.loads(json_match.group(0))
            context_json = parsed
        except json.JSONDecodeError:
            pass

    log = [{"step": "parse", "request_len": len(user_request), "has_context": bool(context_json)}]
    return {
        "user_request": user_request,
        "context_json": context_json,
        "iterations_log": log,
        "clarification_needed": False,
        "clarification_question": "",
        "clarification_answer": state.get('clarification_answer', ''),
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
    clarification_answer = state.get('clarification_answer', '')

    # If user already answered a previous clarification — merge and proceed
    if clarification_answer and clarification_answer.strip():
        enhanced = f"{user_request}\n\nClarification answer: {clarification_answer.strip()}"
        log = state.get('iterations_log', []) + [{"step": "clarify", "decision": "answered", "answer": clarification_answer[:80]}]
        return {
            "user_request": enhanced,
            "clarification_needed": False,
            "iterations_log": log,
        }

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

    # Build examples block from retrieved examples
    examples_block = ""
    if retrieved_examples:
        code_matches = re.findall(r'```lua\s*\n(.*?)\n```', retrieved_examples, re.DOTALL | re.IGNORECASE)
        if code_matches:
            examples_block = "\n\nExamples:\n" + retrieved_examples
        else:
            examples_block = "\n\nReference:\n" + retrieved_examples[:300]

    system_prompt = """You are a Lua 5.5 expert for a LowCode workflow platform.
Generate ONLY raw, executable Lua code based on the task.

RULES:
1. Access variables directly: wf.vars.variableName or wf.initVariables.variableName
2. NO JsonPath (no $.* patterns). Use direct dot notation: wf.vars.data.result
3. For arrays use: _utils.array.new() to create, _utils.array.markAsArray(arr) to mark
4. Always end with: return <result>
5. OUTPUT ONLY pure Lua code. NO markdown fences, NO explanations, NO comments about what you do.
6. Be concise but complete — generate ALL necessary code to solve the task.

VARIABLE ACCESS PATTERNS:
- Read variable: wf.vars.myVar
- Read input: wf.initVariables.inputName
- Nested access: wf.vars.json.IDOC.ZCDF_HEAD.DATUM
- Array iteration: for _, item in ipairs(wf.vars.items) do ... end
- Array creation: local result = _utils.array.new()
"""

    user_prompt = f"Task: {user_request}{context_str}{examples_block}\n\nGenerate Lua code:"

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


def refine_code_node(state: LuaWorkflowState) -> dict:
    """Node 5: Fix errors. Full code context, English system."""
    code = state['generated_code']
    errors = state.get('validation_errors', [])

    system_prompt = """You are a Lua code repair expert.
Fix ONLY the reported errors. Keep the rest of the code intact.
Output RAW Lua code only. No markdown fences, no explanations.
Start with the complete fixed code from beginning to end."""

    user_prompt = f"Original code:\n```lua\n{code}\n```\n\nErrors to fix:\n" + "\n".join(f"- {e}" for e in errors[:3]) + "\n\nFixed complete code:"

    llm = get_chat_model(
        temperature=0.15
    )
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    refined = clean_lua_code(response.content)
    log = state.get('iterations_log', []) + [{"step": "refine", "new_len": len(refined), "errors_addressed": errors[:3]}]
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
Output ONLY the question. Max 12 words. End with '?'"""

    llm = get_chat_model(temperature=0.1)
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=f"Task: {user_request[:100]}")])

    question = re.sub(r'["\'`]*', '', response.content.strip()).split('\n')[0]
    if len(question.split()) > 12:
        question = question[:60].rsplit(' ', 1)[0] + "?"

    # Wrap as valid Lua comment to preserve API contract
    fallback_code = f"-- CLARIFICATION_NEEDED: {question}"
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


def route_after_validate(state: LuaWorkflowState) -> Literal["format", "refine", "fallback"]:
    if state.get('is_valid', False):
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
    
    parse → clarify →─┬─→ respond_clarify → END (user answers, re-calls with answer)
                      │
                      └─→ retrieve → generate → validate →─┬─→ format → END
                                                           │
                                        retry < max? ──────┤
                                                           │
                                         refine → retry ───┘
                                         fallback ─────────┘
    """
    workflow = StateGraph(LuaWorkflowState)

    workflow.add_node("parse", parse_input_node)
    workflow.add_node("clarify", clarify_request_node)
    workflow.add_node("retrieve", retrieve_examples_node)
    workflow.add_node("generate", generate_code_node)
    workflow.add_node("validate", validate_code_node)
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

    workflow.add_conditional_edges(
        "validate",
        route_after_validate,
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
        "clarification_answer": "",
    }

    result = graph.invoke(initial_state)
    return {"code": result.get("final_code", "")}