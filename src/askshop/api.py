"""HTTP service: `uvicorn askshop.api:app --host 0.0.0.0 --port 8000`   (docs at /docs)

  GET  /health   liveness + ask: untested | ready | unavailable (the answering pipeline needs an LLM key)
  POST /search   {query, k, mode}  closest passages with source + section. NO LLM, NO cost, cannot hallucinate.
  POST /ask      {question}        cited, verified answer (answered | conflict | abstained | out_of_scope). Needs an Anthropic key.

Optional shared-secret auth: set ASKSHOP_API_TOKEN and send `Authorization: Bearer <token>`. /health stays open for probes.
`create_app` takes the retriever and pipeline as arguments, so tests (and any other deployment) can inject doubles."""
import hmac
import os
from dataclasses import asdict
from typing import Callable, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

OFF_TOPIC_BELOW = 0.66  # same measured threshold as offline_cli


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(retriever, pipeline_factory: Optional[Callable] = None, token: Optional[str] = None) -> FastAPI:
    """retriever: object with .search(query, k, mode=) and .top_score(query). pipeline_factory: () -> object with .ask(question),
    called once on first /ask (so the service starts and /search works with no API key). token: shared secret, or None for open."""
    app = FastAPI(title="Ask-My-Shop", version="1.0")
    state = {"pipe": None, "pipe_error": None}

    def auth(authorization: str = Header(default="")):
        if token and not hmac.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(401, "missing or wrong bearer token")

    def pipeline():
        if state["pipe"] is None and state["pipe_error"] is None:
            try:
                if pipeline_factory is None:
                    raise RuntimeError("answering is not configured")
                state["pipe"] = pipeline_factory()
            except Exception as e:  # no key, no network: /search must keep working
                state["pipe_error"] = str(e)
        if state["pipe"] is None:
            raise HTTPException(503, f"/ask unavailable ({state['pipe_error']}). /search works without an LLM.")
        return state["pipe"]

    @app.get("/health")
    def health():
        # "untested" until the first /ask tries to build the pipeline (it needs an LLM key): health never pretends to know more than it does
        ask = "unavailable" if pipeline_factory is None or state["pipe_error"] else ("ready" if state["pipe"] else "untested")
        return {"status": "ok", "ask": ask}

    @app.post("/search", dependencies=[Depends(auth)])
    def search(body: SearchIn):
        top = retriever.top_score(body.query)
        hits = retriever.search(body.query, body.k, mode=body.mode)
        return {
            "query": body.query,
            "off_topic": top < OFF_TOPIC_BELOW,
            "best_similarity": round(float(top), 3),
            "results": [{"doc_id": h.doc_id, "section": h.heading, "text": " ".join(h.text.split())[:900], "score": round(float(h.score), 4)}
                        for h in hits],
        }

    @app.post("/ask", dependencies=[Depends(auth)])
    def ask(body: AskIn):
        r = pipeline().ask(body.question)
        return asdict(r) if hasattr(r, "__dataclass_fields__") else r

    return app


def _default_app() -> FastAPI:
    """Production wiring, imported lazily so importing this module (tests, docs) never touches Postgres or the model cache."""
    from .ask_cli import build
    from .config import MODELS_DIR, PG_DSN, SCHEMA
    from .embedder import FastEmbedder
    from .retrieval import Retriever
    from .store import PgStore

    retriever = Retriever(FastEmbedder(cache_dir=MODELS_DIR), PgStore(PG_DSN, schema=SCHEMA))
    return create_app(retriever, lambda: build(os.environ.get("ASKSHOP_LOG_DIR", "logs")), os.environ.get("ASKSHOP_API_TOKEN"))


def __getattr__(name):  # `uvicorn askshop.api:app` builds the real app on first access only
    if name == "app":
        return _default_app()
    raise AttributeError(name)
