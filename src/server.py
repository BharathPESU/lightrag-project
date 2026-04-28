import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query
from lightrag import QueryParam
from rag_engine import build_rag

rag = None

VALID_MODES = ["naive", "local", "global", "hybrid", "mix"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag
    rag = build_rag()
    await rag.initialize_storages()
    yield
    await rag.finalize_storages()


app = FastAPI(lifespan=lifespan)


@app.get("/query")
async def query_endpoint(
    q: str = Query(..., description="Your question"),
    mode: str = Query("mix", description="Query mode")
):
    if mode not in VALID_MODES:
        return {"error": f"Invalid mode. Choose from {VALID_MODES}"}

    result = await rag.aquery(q, param=QueryParam(mode=mode))
    return {"question": q, "mode": mode, "answer": result}