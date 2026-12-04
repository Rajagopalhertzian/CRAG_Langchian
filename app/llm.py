from langchain_groq import ChatGroq
from app.config import get_settings


def get_llm(temperature: float = 0.0):
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=temperature,
        max_retries=2,
    )
