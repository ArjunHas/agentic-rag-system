import logging
import uuid

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI

from custom_types import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RAGChunkAndSrc,
    RAGContext,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
)
from data_loader import embed_texts, load_and_chunk_pdf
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

logger = logging.getLogger("uvicorn")

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logger,
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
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
    logger.info("query: start question=%r top_k=%d", question, top_k)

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
        logger.info("query: retrieve-%d got %d chunks", i, len(found.contexts))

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
        logger.info("query: insufficient context")
        result = RAGQueryResult(
            answer=INSUFFICIENT_ANSWER,
            sources=unique_sources(deduped),
            num_contexts=len(deduped),
            retrieval_queries=retrieval_queries,
            enough_context=False,
        )
        return result.model_dump()

    answer = await ctx.step.run(
        "answer",
        lambda: answer_from_context(question, deduped),
        output_type=str,
    )

    result = RAGQueryResult(
        answer=answer,
        sources=unique_sources(deduped),
        num_contexts=len(deduped),
        retrieval_queries=retrieval_queries,
        enough_context=True,
    )
    logger.info("query: done num_contexts=%d", result.num_contexts)
    return result.model_dump()


app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest):
    data = request.model_dump(exclude_none=True)
    logger.info("POST /ingest pdf_path=%s", data.get("pdf_path"))
    event_ids = await inngest_client.send(
        inngest.Event(name="rag/ingest_pdf", data=data)
    )
    return IngestResponse(event_ids=event_ids)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    data = request.model_dump()
    logger.info("POST /query question=%r", data.get("question"))
    event_ids = await inngest_client.send(
        inngest.Event(name="rag/query_pdf_ai", data=data)
    )
    return QueryResponse(event_ids=event_ids)
