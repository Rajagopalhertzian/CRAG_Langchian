from app.config import get_settings
from app.retrieval import get_vector_store

settings = get_settings()
print("Settings loaded")
print("Chroma collection:", get_vector_store()._collection.name)
print("Groq key configured:", bool(settings.groq_api_key))
print("Tavily key configured:", bool(settings.tavily_api_key))
