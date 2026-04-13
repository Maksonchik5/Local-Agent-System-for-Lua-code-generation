"""
Модуль для получения LLM модели через LangChain.
Поддержка:
1. Ollama (локально на GPU) - для демо и тестирования
2. OpenRouter API - для продакшена
"""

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
    """
    Фабрика для получения Chat Model через LangChain.

    Args:
        backend: Тип бэкенда ("ollama" или "openrouter")
        model: Название модели
        temperature: Температура генерации
        num_ctx: Размер контекста (для Ollama)
        num_predict: Максимальное количество токенов ответа
        **kwargs: Дополнительные параметры

    Returns:
        LangChain Chat Model объект

    Examples:
        # Локальная Ollama модель (демо)
        >>> chat = get_chat_model()  # qwen2.5-coder:3b по умолчанию
        >>> chat = get_chat_model(model="qwen2.5-coder:3b")

        # OpenRouter API
        >>> chat = get_chat_model(
        ...     backend="openrouter",
        ...     model="deepseek/deepseek-v3.2"
        ... )

        # Ollama с кастомными параметрами
        >>> chat = get_chat_model(num_predict=512, temperature=0.5)
    """
    if backend == "ollama" or os.getenv("OPENROUTER_USE", "true").lower() == "false":
        from langchain_ollama import ChatOllama

        model_name = model or os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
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

    elif backend == "openrouter":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError("Установите OPENROUTER_API_KEY в файле .env")

        model_name = model or "qwen/qwen2.5-coder-7b-instruct"

        chat = ChatOpenAI(
            model=model_name,
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=temperature,
            **kwargs,
        )
        return chat

    else:
        raise ValueError(f"Неизвестный тип бэкенда: {backend}. Используйте 'ollama' или 'openrouter'")
