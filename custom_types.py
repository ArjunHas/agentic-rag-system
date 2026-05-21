import pydantic


class GuardrailViolation(pydantic.BaseModel):
    rule: str
    message: str


class GuardrailResult(pydantic.BaseModel):
    passed: bool
    violations: list[GuardrailViolation] = []


class RAGContext(pydantic.BaseModel):
    source: str
    chunk_index: int
    text: str


class RAGChunkAndSrc(pydantic.BaseModel):
    chunks: list[str]
    source_id: str | None = None


class RAGUpsertResult(pydantic.BaseModel):
    ingested: int


class RAGSearchResult(pydantic.BaseModel):
    contexts: list[RAGContext]


class RAGRetrievalQueries(pydantic.BaseModel):
    queries: list[str]


class RAGEnoughContext(pydantic.BaseModel):
    enough_context: bool


class RAGQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
    retrieval_queries: list[str]
    enough_context: bool
    guardrails_passed: bool = True
    guardrail_violations: list[str] = pydantic.Field(default_factory=list)
    request_id: str | None = None


class IngestRequest(pydantic.BaseModel):
    pdf_path: str
    source_id: str | None = None


class QueryRequest(pydantic.BaseModel):
    question: str
    top_k: int = pydantic.Field(default=5, ge=1, le=20)


class IngestResponse(pydantic.BaseModel):
    event_ids: list[str]
    request_id: str


class QueryResponse(pydantic.BaseModel):
    event_ids: list[str]
    request_id: str


class GuardrailErrorResponse(pydantic.BaseModel):
    detail: str
    violations: list[GuardrailViolation]
    request_id: str


class HealthResponse(pydantic.BaseModel):
    status: str
    qdrant: str


class MetricsResponse(pydantic.BaseModel):
    counters: dict[str, int]
