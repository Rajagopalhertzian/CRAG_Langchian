from fastapi import FastAPI, HTTPException
from app.schemas import AskRequest, AskResponse
from app.pipeline import answer_question

app = FastAPI(
    title="Corrective RAG API",
    version="1.0.0",
    description="LangChain CRAG with Groq, Chroma, Hugging Face embeddings and optional Tavily search.",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        return answer_question(request.question, request.mode, request.use_web)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
