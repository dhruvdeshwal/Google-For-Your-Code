"""
Thin wrapper around the Groq SDK. Centralized here so every other module
(intent classifier, final answer generation) calls through one place —
makes it easy to swap models or add the Ollama fallback later (Phase 5).
"""
from groq import Groq

from app.config import settings

# Fast + cheap model, good for short classification/structured tasks.
# Swap to a larger model (e.g. llama-3.3-70b-versatile) for the final
# answer-generation step later if quality needs it.
DEFAULT_MODEL = "llama-3.1-8b-instant"

_client: Groq | None = None


def get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=settings.GROQ_API_KEY)
    return _client


def chat(prompt: str, system: str | None = None, model: str = DEFAULT_MODEL, temperature: float = 0.0) -> str:
    """
    Single-turn chat completion. temperature=0.0 by default since most of
    our uses (classification, structured answers) want deterministic,
    low-creativity output rather than variety.
    """
    client = get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content
