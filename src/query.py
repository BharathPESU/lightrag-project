import asyncio
import sys
from lightrag import QueryParam
from rag_engine import build_rag

VALID_MODES = ["naive", "local", "global", "hybrid", "mix"]


async def query(question: str, mode: str = "mix") -> None:
    if mode not in VALID_MODES:
        print(f"Invalid mode: {mode}. Choose from: {VALID_MODES}")
        sys.exit(1)

    rag = build_rag()
    await rag.initialize_storages()

    result = await rag.aquery(question, param=QueryParam(mode=mode))

    print(f"\n{'─' * 60}")
    print(f"MODE: {mode.upper()}")
    print(f"{'─' * 60}")
    print(result)
    print(f"{'─' * 60}\n")

    await rag.finalize_storages()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run src/query.py \"your question\" [mode]")
        print(f"Modes: {VALID_MODES}")
        sys.exit(1)

    question = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "mix"
    asyncio.run(query(question, mode))