from __future__ import annotations

from fastapi import APIRouter, HTTPException

from search.query import SearchRequest, SearchResponse, run_search
from search.store import SearchStore


def build_router(store: SearchStore) -> APIRouter:
    router = APIRouter()

    @router.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        if req.mode != "keyword":
            raise HTTPException(status_code=501, detail="semantic search is not available yet")
        conn = store.connect()
        try:
            return run_search(conn, req)
        finally:
            conn.close()

    return router
