import os
from functools import partial
from dotenv import load_dotenv

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.base import EmbeddingFunc
from tokenizer import make_tokenizer

load_dotenv()

LLM_MODEL      = "llama3.2:3b"
EMBED_MODEL    = "nomic-embed-text"
WORKING_DIR    = "rag_storage"


def build_rag() -> LightRAG:
    # Wrap the ollama call with a higher timeout
    llm_func = partial(
        ollama_model_complete,
        host="http://localhost:11434",
        timeout=600,        # increase from default 360s to 600s
    )

    embed_func = EmbeddingFunc(
        embedding_dim=768, 
        max_token_size=8192,
        func=partial(ollama_embed.func, embed_model=EMBED_MODEL),
    )

    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=llm_func,
        llm_model_name=LLM_MODEL,
        embedding_func=embed_func,
        tokenizer=make_tokenizer(),

        # Fix timeout and concurrency for slow local models
        llm_model_max_async=1,          # run only 1 LLM call at a time
        embedding_batch_num=1,          # embed one chunk at a time
        chunk_token_size=200,           # smaller chunks = faster per LLM call
        chunk_overlap_token_size=20,    # small overlap
        entity_extract_max_gleaning=0,  # disable retry gleaning passes
    )

    return rag
