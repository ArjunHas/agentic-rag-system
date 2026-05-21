import logging
import uuid

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from custom_types import (
    GuardrailErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
    RAGChunkAndSrc,
    RAGContext,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
)
from data_loader import embed_texts, load_and_chunk_pdf
from guardrails import (
    POLICY_REFUSAL,
    check_ingest_input,
    check_query_input,
    policy_blocked_result,
    sanitize_answer,
)
from observability import (
    RequestContextMiddleware,
    configure_logging,
    get_request_id,
    increment,
    log_event,
    snapshot_metrics,
)
from rag_agent import (
    INSUFFICIENT_ANSWER,
    answer_from_context,
    deduplicate_contexts,
    evaluate_context,
    generate_retrieval_queries,
    plan_retrieval,
    unique_sources,
)
from vector_db import QdrantStorage

load_dotenv()
configure_logging()

logger = logging.getLogger("rag.service")

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    pdf_path = ctx.event.data["pdf_path"]
    ingest_guard = check_ingest_input(pdf_path)
    if not ingest_guard.passed:
        log_event(
            "guardrail_block",
            stage="ingest",
            violations=[v.model_dump() for v in ingest_guard.violations],
        )
        raise inngest.NonRetriableError(
            "Ingest blocked by guardrails: "
            + "; ".join(v.message for v in ingest_guard.violations)
        )

    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(chunks))
        ]
        payloads = [
            {"source": source_id, "chunk_index": i, "text": chunks[i]}
            for i in range(len(chunks))
        ]
        storage = QdrantStorage()
        storage.upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run(
        "load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc
    )
    ingested = await ctx.step.run(
        "embed-and-upsert",
        lambda: _upsert(chunks_and_src),
        output_type=RAGUpsertResult,
    )
    return ingested.model_dump()


def _search(query: str, top_k: int) -> RAGSearchResult:
    query_vector = embed_texts([query])[0]
    store = QdrantStorage()
    found = store.search(query_vector, top_k)
    contexts = [RAGContext.model_validate(c) for c in found["contexts"]]
    return RAGSearchResult(contexts=contexts)


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    request_id = ctx.event.data.get("request_id")

    input_guard = check_query_input(question)
    if not input_guard.passed:
        increment("guardrail_blocks_input")
        log_event(
            "guardrail_block",
            stage="query_input",
            request_id=request_id,
            violations=[v.model_dump() for v in input_guard.violations],
        )
        return policy_blocked_result(request_id, input_guard.violations)

    log_event("query_start", request_id=request_id, top_k=top_k)

    plan = await ctx.step.run("plan", lambda: plan_retrieval(question), output_type=str)

    retrieval_queries = await ctx.step.run(
        "generate-retrieval-queries",
        lambda: generate_retrieval_queries(question, plan),
        output_type=list[str],
    )

    all_contexts: list[RAGContext] = []
    for i, query in enumerate(retrieval_queries):
        found = await ctx.step.run(
            f"retrieve-{i}",
            lambda q=query: _search(q, top_k),
            output_type=RAGSearchResult,
        )
        all_contexts.extend(found.contexts)

    deduped = await ctx.step.run(
        "deduplicate",
        lambda: deduplicate_contexts(all_contexts),
        output_type=list[RAGContext],
    )

    enough_context = await ctx.step.run(
        "evaluate-context",
        lambda: evaluate_context(question, deduped),
        output_type=bool,
    )

    if not enough_context:
        result = RAGQueryResult(
            answer=INSUFFICIENT_ANSWER,
            sources=unique_sources(deduped),
            num_contexts=len(deduped),
            retrieval_queries=retrieval_queries,
            enough_context=False,
            request_id=request_id,
        )
        log_event("query_done", request_id=request_id, enough_context=False)
        return result.model_dump()

    answer = await ctx.step.run(
        "answer",
        lambda: answer_from_context(question, deduped),
        output_type=str,
    )

    sanitized, output_guard = sanitize_answer(answer)
    guard_messages = [v.message for v in output_guard.violations]
    if not output_guard.passed:
        increment("guardrail_blocks_output")
        log_event(
            "guardrail_block",
            stage="query_output",
            request_id=request_id,
            violations=[v.model_dump() for v in output_guard.violations],
        )
        sanitized = POLICY_REFUSAL

    result = RAGQueryResult(
        answer=sanitized,
        sources=unique_sources(deduped),
        num_contexts=len(deduped),
        retrieval_queries=retrieval_queries,
        enough_context=True,
        guardrails_passed=output_guard.passed,
        guardrail_violations=guard_messages,
        request_id=request_id,
    )
    log_event(
        "query_done",
        request_id=request_id,
        enough_context=True,
        guardrails_passed=result.guardrails_passed,
        num_contexts=result.num_contexts,
    )
    return result.model_dump()


app = FastAPI(
    title="Agentic RAG Service",
    description="PDF ingest and agentic Q&A with guardrails and observability.",
    version="0.1.0",
)
app.add_middleware(RequestContextMiddleware)

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])


def _guardrail_http_error(result, detail: str) -> HTTPException:
    increment("guardrail_blocks_input")
    rid = get_request_id() or ""
    log_event("guardrail_block", stage="api", detail=detail, request_id=rid)
    return HTTPException(
        status_code=422,
        detail=GuardrailErrorResponse(
            detail=detail,
            violations=result.violations,
            request_id=rid,
        ).model_dump(),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    try:
        QdrantStorage().client.get_collections()
        qdrant_status = "ok"
    except Exception as exc:
        logger.warning("health: qdrant unavailable: %s", exc)
        qdrant_status = "unavailable"
    status = "ok" if qdrant_status == "ok" else "degraded"
    return HealthResponse(status=status, qdrant=qdrant_status)


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    return MetricsResponse(counters=snapshot_metrics())


@app.post("/ingest", response_model=IngestResponse, status_code=202)
async def ingest(request: IngestRequest):
    increment("ingest_requests")
    guard = check_ingest_input(request.pdf_path)
    if not guard.passed:
        raise _guardrail_http_error(guard, "Ingest request blocked by guardrails")

    rid = get_request_id() or str(uuid.uuid4())
    data = {**request.model_dump(exclude_none=True), "request_id": rid}
    log_event("ingest_enqueued", request_id=rid, pdf_path=request.pdf_path)
    event_ids = await inngest_client.send(
        inngest.Event(name="rag/ingest_pdf", data=data)
    )
    return IngestResponse(event_ids=event_ids, request_id=rid)


@app.post("/query", response_model=QueryResponse, status_code=202)
async def query(request: QueryRequest):
    increment("query_requests")
    guard = check_query_input(request.question)
    if not guard.passed:
        raise _guardrail_http_error(guard, "Query request blocked by guardrails")

    rid = get_request_id() or str(uuid.uuid4())
    data = {**request.model_dump(), "request_id": rid}
    log_event("query_enqueued", request_id=rid)
    event_ids = await inngest_client.send(
        inngest.Event(name="rag/query_pdf_ai", data=data)
    )
    return QueryResponse(event_ids=event_ids, request_id=rid)
