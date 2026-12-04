import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import get_settings
from app.retrieval import get_vector_store


SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


def load_documents(data_dir: str | None = None) -> list[Document]:
    settings = get_settings()
    directory = Path(data_dir or settings.data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    documents: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        elif suffix == ".docx":
            loaded = Docx2txtLoader(str(path)).load()
        else:
            loaded = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
        for doc in loaded:
            doc.metadata["source"] = path.name
            doc.metadata["source_path"] = str(path)
        documents.extend(loaded)
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        page = str(chunk.metadata.get("page", "na"))
        start = str(chunk.metadata.get("start_index", "na"))
        raw = f"{source}|{page}|{start}|{chunk.page_content}"
        chunk_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
        chunk.metadata["chunk_id"] = chunk_id
        chunk.metadata["document_id"] = hashlib.sha256(source.encode()).hexdigest()[:12]
    return chunks


def ingest(data_dir: str | None = None, reset: bool = False) -> dict:
    docs = load_documents(data_dir)
    if not docs:
        raise RuntimeError("No supported files found. Add PDF, DOCX, TXT, or MD files to data/.")
    chunks = split_documents(docs)
    store = get_vector_store()
    if reset:
        store.reset_collection()
    store.add_documents(chunks, ids=[d.metadata["chunk_id"] for d in chunks])
    return {"documents": len(docs), "chunks": len(chunks), "collection": "crag_knowledge"}
