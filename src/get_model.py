import os
from typing import Optional, Dict, Any

def get_chat_model(
    backend: str = "ollama",
    model: Optional[str] = None,
    temperature: float = 0.2,
    num_ctx: int = 4096,
    num_predict: int = 1024,
    **kwargs,
):
    if backend == "ollama" or os.getenv("OPENROUTER_USE", "true").lower() == "false":
        from langchain_ollama import ChatOllama

        model_name = model or os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

        chat = ChatOllama(
            model=model_name,
            base_url=host,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            **kwargs,
        )
        return chat

    else:
        raise ValueError(f"Неизвестный тип бэкенда: {backend}. Используйте 'ollama'")
