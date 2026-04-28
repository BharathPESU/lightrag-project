import asyncio
from pathlib import Path
from rag_engine import build_rag


async def ingest_folder(folder: str = "data") -> None:
    files = list(Path(folder).glob("*.txt"))
    if not files:
        print(f"No .txt files found in {folder}/")
        return

    rag = build_rag()
    await rag.initialize_storages()

    for file in files:
        text = file.read_text(encoding="utf-8")
        print(f"Ingesting: {file.name} ({len(text):,} chars)")
        await rag.ainsert(text, file_paths=str(file))

    await rag.finalize_storages()
    print(f"Done. Ingested {len(files)} files into knowledge graph.")


if __name__ == "__main__":
    asyncio.run(ingest_folder())