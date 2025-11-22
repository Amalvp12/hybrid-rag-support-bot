import json
import os
import requests
import numpy as np
import faiss
import time

CHUNKS_PATH = "processed/chunks.json"
INDEX_DIR = "models"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"


def embed_text_with_ollama(text, model="nomic-embed-text"):
    payload = {"model": model, "input": text}
    response = requests.post(OLLAMA_EMBED_URL, json=payload)
    data = response.json()
    return np.array(data["embedding"], dtype="float32")


def main():
    # Load chunk data
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    os.makedirs(INDEX_DIR, exist_ok=True)

    embeddings = []
    metadata = []

    print("\nGenerating embeddings using Ollama...\n")

    start = time.time()

    for idx, chunk in enumerate(chunks):
        text = chunk["text"]

        # Generate embedding
        emb = embed_text_with_ollama(text)
        embeddings.append(emb)

        metadata.append({
            "id": idx,
            "page": chunk["page"],
            "chapter": chunk["chapter"],
            "text": chunk["text"],
        })

        if (idx + 1) % 5 == 0:
            print(f"Embedded {idx+1}/{len(chunks)} chunks...")

    print(f"\nAll embeddings generated in {time.time() - start:.2f} seconds.\n")

    # Create FAISS index
    embeddings_np = np.vstack(embeddings).astype("float32")
    faiss.normalize_L2(embeddings_np)

    dim = embeddings_np.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings_np)

    faiss.write_index(index, os.path.join(INDEX_DIR, "faiss.index"))

    with open(os.path.join(INDEX_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("FAISS index saved as models/faiss.index")
    print("Metadata saved as models/meta.json\n")


if __name__ == "__main__":
    main()
