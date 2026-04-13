"""FastAPI entrypoint для LocalScript API."""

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
    """Публичный контракт организаторов.
    
    context_json можно передать отдельно (опционально), а если он встроен
    прямо в текст prompt — его извлечёт parse_input_node внутри workflow.
    """

    prompt: str = Field(..., description="Текст задачи на естественном языке")
    context_json: dict[str, Any] | None = Field(
        default=None,
        description="Опциональный JSON-контекст: {'wf': {'vars': {...}}}",
    )


class GenerateResponse(BaseModel):
    """Минимальный ответ по контракту"""

    code: str = Field(..., description="Сгенерированный Lua-код")


class HealthResponse(BaseModel):
    """Ответ health-check."""

    status: str


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Простой health-check."""
    return HealthResponse(status="ok")


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    """Сгенерировать Lua-код по публичному контракту."""
    try:
        result = run_lua_workflow(
            user_request=request.prompt,
            context_json=request.context_json or {},
        )
        code = result.get("code")
        if not code:
            raise ValueError("Workflow не вернул code")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateResponse(code=code)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)