import time
from langchain_core.output_parsers import StrOutputParser
from app.config import get_settings
from app.llm import get_llm
from app.prompts import EVALUATOR_PROMPT, REWRITE_PROMPT, ANSWER_PROMPT
from app.schemas import RetrievalAssessment
from app.retrieval import retrieve
from app.web_search import tavily_search


def _format_local(doc, index: int) -> dict:
    md = doc.metadata
    source = md.get("source", "unknown")
    page = md.get("page")
    label = f"{source}" + (f", page {int(page) + 1}" if isinstance(page, (int, float)) else "")
    return {
        "id": md.get("chunk_id", f"retrieved-{index}"),
        "label": label,
        "kind": "local",
        "content": doc.page_content,
        "metadata": md,
    }


def _format_evidence(items: list[dict]) -> tuple[str, list[dict]]:
    lines, sources = [], []
    for i, item in enumerate(items, start=1):
        label = f"S{i}"
        lines.append(f"[{label}] {item['label']}\n{item['content']}")
        sources.append({
            "label": label,
            "type": item["kind"],
            "title": item["label"],
            "url": item.get("url"),
            "metadata": item.get("metadata", {}),
        })
    return "\n\n".join(lines), sources


def _evaluate(question: str, docs: list[dict]) -> RetrievalAssessment:
    if not docs:
        return RetrievalAssessment(score=0.0, label="Incorrect",
                                   rationale="No local documents were retrieved.", useful_chunk_ids=[])
    llm = get_llm()
    structured = llm.with_structured_output(RetrievalAssessment)
    chain = EVALUATOR_PROMPT | structured
    compact = "\n\n".join(
        f"chunk_id={d['id']}\n{d['content'][:3500]}" for d in docs
    )
    result = chain.invoke({"question": question, "documents": compact})
    valid_ids = {d["id"] for d in docs}
    result.useful_chunk_ids = [cid for cid in result.useful_chunk_ids if cid in valid_ids]
    return result


def _rewrite(question: str) -> str:
    chain = REWRITE_PROMPT | get_llm() | StrOutputParser()
    rewritten = chain.invoke({"question": question}).strip()
    return rewritten or question


def _generate(question: str, evidence_items: list[dict]) -> str:
    evidence, _ = _format_evidence(evidence_items)
    if not evidence:
        evidence = "No usable evidence was available."
    chain = ANSWER_PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({"question": question, "evidence": evidence})


def run_rag(question: str) -> dict:
    start = time.perf_counter()
    t0 = time.perf_counter()
    docs = retrieve(question)
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
    local = [_format_local(doc, i) for i, doc in enumerate(docs)]
    t0 = time.perf_counter()
    answer = _generate(question, local)
    generation_ms = round((time.perf_counter() - t0) * 1000, 2)
    _, sources = _format_evidence(local)
    return {
        "answer": answer, "mode": "rag", "route": "LocalOnly", "sources": sources,
        "trace": {"retrieved_count": len(local), "retrieval_ms": retrieval_ms,
                  "generation_ms": generation_ms,
                  "total_ms": round((time.perf_counter() - start) * 1000, 2)}
    }


def run_crag(question: str, use_web: bool = True) -> dict:
    settings = get_settings()
    start = time.perf_counter()
    t0 = time.perf_counter()
    docs = retrieve(question)
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
    local = [_format_local(doc, i) for i, doc in enumerate(docs)]

    t0 = time.perf_counter()
    assessment = _evaluate(question, local)
    evaluation_ms = round((time.perf_counter() - t0) * 1000, 2)

    if assessment.label == "Correct" and assessment.score >= settings.correct_threshold:
        route = "Correct"
        selected_local = [d for d in local if d["id"] in assessment.useful_chunk_ids]
        if not selected_local:
            selected_local = local
        should_search = False
    elif assessment.label == "Incorrect" or assessment.score <= settings.incorrect_threshold:
        route = "Incorrect"
        selected_local = []
        should_search = True
    else:
        route = "Ambiguous"
        selected_local = [d for d in local if d["id"] in assessment.useful_chunk_ids]
        if not selected_local:
            selected_local = local
        should_search = True

    web_items, web_trace = [], {"attempted": False, "succeeded": False, "error": None}
    rewrite_ms = 0.0
    web_ms = 0.0
    rewritten_query = None
    if should_search and use_web and settings.enable_web_search:
        t0 = time.perf_counter()
        try:
            rewritten_query = _rewrite(question)
        except Exception as exc:
            rewritten_query = question
            web_trace = {"attempted": False, "succeeded": False,
                         "error": f"Query rewrite failed; original query used: {exc}"}
        rewrite_ms = round((time.perf_counter() - t0) * 1000, 2)
        t0 = time.perf_counter()
        web_items, actual_trace = tavily_search(rewritten_query)
        web_ms = round((time.perf_counter() - t0) * 1000, 2)
        if actual_trace.get("attempted") or actual_trace.get("error"):
            web_trace = actual_trace
        for item in web_items:
            selected_local.append({
                "id": f"web-{item['id']}", "label": item["title"],
                "kind": "web", "content": item["content"], "url": item["url"],
                "metadata": {},
            })

    # Deduplicate by stable ID, preserving first occurrence.
    unique, seen = [], set()
    for item in selected_local:
        if item["id"] not in seen:
            unique.append(item)
            seen.add(item["id"])

    t0 = time.perf_counter()
    answer = _generate(question, unique)
    generation_ms = round((time.perf_counter() - t0) * 1000, 2)
    _, sources = _format_evidence(unique)
    return {
        "answer": answer, "mode": "crag", "route": route, "sources": sources,
        "trace": {
            "retrieved_count": len(local),
            "selected_local_count": sum(x["kind"] == "local" for x in unique),
            "web_result_count": len(web_items),
            "assessment": assessment.model_dump(),
            "rewritten_query": rewritten_query,
            "web": web_trace,
            "timings_ms": {
                "retrieval": retrieval_ms, "evaluation": evaluation_ms,
                "rewrite": rewrite_ms, "web": web_ms, "generation": generation_ms,
                "total": round((time.perf_counter() - start) * 1000, 2),
            },
        },
    }


def answer_question(question: str, mode: str = "crag", use_web: bool = True) -> dict:
    question = question.strip()
    if len(question) < 3:
        raise ValueError("Question must contain at least 3 characters.")
    if mode == "rag":
        return run_rag(question)
    if mode == "crag":
        return run_crag(question, use_web=use_web)
    raise ValueError("mode must be 'rag' or 'crag'")
