import asyncio
import ollama

async def main():
    client = ollama.AsyncClient()
    try:
        resp = await client.embed(model="llama3.2:1b", input=["test"])
        import numpy as np
        arr = np.array(resp['embeddings'])
        print(f"Shape: {arr.shape}")
        print(f"Size: {arr.size}")
    finally:
        await client._client.aclose()

if __name__ == "__main__":
    asyncio.run(main())
