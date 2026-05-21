import pydantic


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


class IngestRequest(pydantic.BaseModel):
    pdf_path: str
    source_id: str | None = None


class QueryRequest(pydantic.BaseModel):
    question: str
    top_k: int = 5


class IngestResponse(pydantic.BaseModel):
    event_ids: list[str]


class QueryResponse(pydantic.BaseModel):
    event_ids: list[str]
