"""
Talking Agent — агент-помощник, который:
1. Поддерживает разговор на любые темы
2. На запросы по Lua/LowCode вызывает workflow генерации кода
3. Задаёт уточняющие вопросы если нужно
"""

import json
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from src.get_model import get_chat_model
from src.workflow.luacode_workflow import run_lua_workflow

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise EnvironmentError("Установите OPENROUTER_API_KEY в файле .env")


# ============================================================
# Tool: Lua Code Generator
# ============================================================

@tool
def generate_lua_code(user_request: str, context_json: str = "{}") -> str:
    """
    Вызывает workflow генерации Lua-кода для LowCode платформы.
    Используй когда пользователь просит написать, создать, сгенерировать код на Lua.

    Args:
        user_request: Запрос пользователя на естественном языке
        context_json: JSON контекст (wf.vars) в виде строки
    """
    try:
        context = json.loads(context_json) if isinstance(context_json, str) else context_json
    except json.JSONDecodeError:
        context = {}

    result = run_lua_workflow(
        user_request=user_request,
        context_json=context,
    )

    if result.get("final_response"):
        return result["final_response"]
    elif result.get("final_code"):
        return f"```lua\n{result['final_code']}\n```"
    else:
        return "Не удалось сгенерировать код. Попробуйте переформулировать запрос."


# ============================================================
# Agent
# ============================================================

SYSTEM_PROMPT = """Ты — ассистент для генерации Lua-кода на LowCode платформе.

Твои возможности:
- Генерация Lua-кода для LowCode через инструмент generate_lua_code
- Поддержание разговора на любые темы

Правила:
- Если пользователь просит написать/создать/сгенерировать код на Lua — используй инструмент generate_lua_code
- Если запрос не про код — отвечай просто, поддерживай разговор
- Отвечай на русском языке
- Если пользователь задаёт уточняющие вопросы по предыдущему коду — можешь ответить сам или снова вызвать инструмент
"""


def create_talking_agent():
    """Создание talking agent с инструментами и памятью."""
    llm = get_chat_model(backend="openrouter", temperature=0.2)

    checkpointer = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[generate_lua_code],
        checkpointer=checkpointer,
        system_prompt=SYSTEM_PROMPT,
    )

    return agent


def run_conversation(agent, user_message: str, thread_id: str = "default"):
    """
    Удобная обёртка для вызова агента.

    Args:
        agent: Созданный агент
        user_message: Сообщение пользователя
        thread_id: ID потока разговора (для сохранения контекста)

    Returns:
        str: Ответ агента
    """
    config = {"configurable": {"thread_id": thread_id}}

    result = agent.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    # Извлекаем последнее AI-сообщение
    ai_messages = [m for m in result["messages"] if hasattr(m, "content") and m.type == "ai"]
    if ai_messages:
        return ai_messages[-1].content

    return "Нет ответа"
