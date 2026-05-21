import json
import logging

from openai import OpenAI

from custom_types import RAGContext, RAGEnoughContext, RAGRetrievalQueries

logger = logging.getLogger(__name__)
client = OpenAI()
CHAT_MODEL = "gpt-4o-mini"
INSUFFICIENT_ANSWER = (
    "I could not find enough information in the provided documents to answer that."
)


def _chat(messages: list[dict], temperature: float = 0.2) -> str:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=1024,
    )
    return response.choices[0].message.content.strip()


def _parse_json(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())


def plan_retrieval(question: str) -> str:
    logger.info("plan: creating retrieval plan")
    plan = _chat(
        [
            {
                "role": "system",
                "content": (
                    "You plan retrieval for a RAG system. "
                    "Describe what information to look for and which angles to search."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nWrite a short retrieval plan.",
            },
        ]
    )
    logger.info("plan: done (%d chars)", len(plan))
    return plan


def generate_retrieval_queries(question: str, plan: str) -> list[str]:
    logger.info("queries: generating retrieval queries")
    content = _chat(
        [
            {
                "role": "system",
                "content": (
                    "Generate 2-3 search queries for a vector database. "
                    'Respond with JSON only: {"queries": ["...", "..."]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Retrieval plan:\n{plan}\n\n"
                    "Return 2-3 diverse search queries."
                ),
            },
        ]
    )
    parsed = RAGRetrievalQueries.model_validate(_parse_json(content))
    queries = [q.strip() for q in parsed.queries if q.strip()][:3]
    if len(queries) < 2:
        queries = list(dict.fromkeys([question, *queries]))[:3]
    logger.info("queries: generated %s", queries)
    return queries


def deduplicate_contexts(contexts: list[RAGContext]) -> list[RAGContext]:
    logger.info("dedupe: starting with %d chunks", len(contexts))
    seen: set[tuple[str, int]] = set()
    deduped: list[RAGContext] = []
    for ctx in contexts:
        key = (ctx.source, ctx.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ctx)
    logger.info("dedupe: kept %d unique chunks", len(deduped))
    return deduped


def evaluate_context(question: str, contexts: list[RAGContext]) -> bool:
    logger.info("evaluate: checking %d chunks", len(contexts))
    if not contexts:
        logger.info("evaluate: no context available")
        return False

    context_block = _format_context_block(contexts)
    content = _chat(
        [
            {
                "role": "system",
                "content": (
                    "Decide if the retrieved context can answer the question. "
                    'Respond with JSON only: {"enough_context": true} or {"enough_context": false}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Context:\n{context_block}\n\n"
                    "Can this context fully answer the question?"
                ),
            },
        ]
    )
    enough = RAGEnoughContext.model_validate(_parse_json(content)).enough_context
    logger.info("evaluate: enough_context=%s", enough)
    return enough


def answer_from_context(question: str, contexts: list[RAGContext]) -> str:
    logger.info("answer: generating from %d chunks", len(contexts))
    context_block = _format_context_block(contexts)
    answer = _chat(
        [
            {
                "role": "system",
                "content": (
                    "Answer only using the provided context. "
                    "If the context does not contain the answer, say you cannot answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_block}\n\n"
                    f"Question: {question}\n\n"
                    "Answer concisely using only the context above."
                ),
            },
        ]
    )
    logger.info("answer: done (%d chars)", len(answer))
    return answer


def _format_context_block(contexts: list[RAGContext]) -> str:
    lines = []
    for ctx in contexts:
        lines.append(
            f"[source={ctx.source} chunk={ctx.chunk_index}]\n{ctx.text}"
        )
    return "\n\n".join(lines)


def unique_sources(contexts: list[RAGContext]) -> list[str]:
    return sorted({ctx.source for ctx in contexts if ctx.source})
