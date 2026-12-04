from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from app.config import get_settings


_vector_store = None


def get_vector_store() -> Chroma:
    global _vector_store
    if _vector_store is None:
        settings = get_settings()
        embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        _vector_store = Chroma(
            collection_name="crag_knowledge",
            embedding_function=embeddings,
            persist_directory=settings.chroma_dir,
        )
    return _vector_store


def retrieve(question: str, k: int | None = None):
    settings = get_settings()
    return get_vector_store().similarity_search(question, k=k or settings.top_k)


def reset_store() -> None:
    get_vector_store().reset_collection()
