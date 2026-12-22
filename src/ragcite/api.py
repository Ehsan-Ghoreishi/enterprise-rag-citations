"""Local HTTP API (FastAPI). Bind it to 127.0.0.1 only: there is no authentication."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


def create_app(pipeline) -> FastAPI:
    app = FastAPI(title="enterprise-rag-citations", version="0.1")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        res = pipeline.ask(req.question.strip())
        if not res["ok"]:
            raise HTTPException(status_code=502, detail="answer generation failed")   # details stay in the server log, not in the response
        return res

    return app
