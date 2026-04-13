"""FastAPI entrypoint для LocalScript API."""

import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Позволяет запускать файл напрямую из каталога src:
# `uv run main.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.workflow.luacode_workflow import run_lua_workflow


load_dotenv()

app = FastAPI(
    title="LocalScript API",
    version="1.0.0",
    description="Локальный API для генерации Lua-кода",
)


class GenerateRequest(BaseModel):
    """Публичный контракт организаторов"""

    prompt: str = Field(..., description="Текст задачи на естественном языке")


class GenerateResponse(BaseModel):
    """Минимальный ответ по контракту"""

    code: str = Field(..., description="Сгенерированный Lua-код")


class HealthResponse(BaseModel):
    """Ответ health-check."""

    status: str


def extract_context_from_prompt(prompt: str) -> tuple[str, dict[str, Any]]:
    """Пытается извлечь JSON-контекст из prompt.

    Поддерживает сценарий, когда пользователь передаёт и текст задачи, и JSON
    в одном поле `prompt`. Если JSON не найден, возвращает пустой контекст.
    """
    decoder = json.JSONDecoder()

    for start_index, char in enumerate(prompt):
        if char != "{":
            continue

        try:
            parsed, end_index = decoder.raw_decode(prompt[start_index:])
        except json.JSONDecodeError:
            continue

        if not isinstance(parsed, dict):
            continue

        cleaned_prompt = (prompt[:start_index] + prompt[start_index + end_index:]).strip()
        return cleaned_prompt or prompt.strip(), parsed

    return prompt.strip(), {}


def generate_lua_code(prompt: str) -> str:
    """Адаптер между публичным API и внутренним workflow."""
    user_request, context_json = extract_context_from_prompt(prompt)

    result = run_lua_workflow(
        user_request=user_request,
        context_json=context_json,
    )

    code = result.get("final_code")
    if not code:
        raise ValueError("Workflow не вернул final_code")

    return code


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Простой health-check."""
    return HealthResponse(status="ok")


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    """Сгенерировать Lua-код по публичному контракту."""
    try:
        code = generate_lua_code(request.prompt)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateResponse(code=code)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
