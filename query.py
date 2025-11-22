import time
import json
import numpy as np
import requests
import faiss

INDEX_PATH = "models/faiss.index"
META_PATH = "models/meta.json"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_LLM_URL = "http://localhost:11434/api/generate"


def embed(text, model="nomic-embed-text"):
    payload = {"model": model, "input": text}
    r = requests.post(OLLAMA_EMBED_URL, json=payload)
    return np.array(r.json()["embedding"], dtype="float32")


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta


def search(query_text, top_k=5):
    index, meta = load_index()

    # Identify chapter names from query
    chapter_candidates = []
    query_lower = query_text.lower()

    if "calibrat" in query_lower:
        chapter_candidates.append("Chapter 3")

    if "setup" in query_lower:
        chapter_candidates.append("Chapter 3")

    if "imu" in query_lower:
        chapter_candidates.append("Chapter 3")

    if "compass" in query_lower:
        chapter_candidates.append("Chapter 3")

    # If no chapter match found → fall back to global search
    chapter_filtered_meta = []
    chapter_filtered_ids = []

    for i, chunk in enumerate(meta):
        if not chapter_candidates:
            chapter_filtered_meta.append(chunk)
            chapter_filtered_ids.append(i)
        else:
            for c in chapter_candidates:
                if c.lower() in chunk["chapter"].lower():
                    chapter_filtered_meta.append(chunk)
                    chapter_filtered_ids.append(i)
                    break

    # Build matrix of selected embeddings
    vectors = index.reconstruct_n(0, index.ntotal)
    vectors = np.array(vectors, dtype="float32")

    # Filter vector matrix
    filtered_vectors = vectors[chapter_filtered_ids]

    # Create temporary FAISS index
    dim = filtered_vectors.shape[1]
    temp_index = faiss.IndexFlatL2(dim)
    temp_index.add(filtered_vectors)

    # Embed query
    q_emb = embed(query_text).reshape(1, -1)
    faiss.normalize_L2(q_emb)

    # Perform search
    scores, local_ids = temp_index.search(q_emb, top_k)

    # Map local IDs back to original global IDs
    global_ids = [chapter_filtered_ids[i] for i in local_ids[0]]

    # Retrieve final chunks
    results = [meta[i] for i in global_ids]

    return results, 0.0  # retrieval time not needed now

# ✔ FIXED FUNCTION — STREAMING-Ollama SAFE VERSION
def ask_llm(question, context):
    prompt = f"""
You are a drone support expert. Use ONLY the context below to answer.

Context:
{context}

Question: {question}

If the answer is not in the context, say "I don't know".
"""

    t0 = time.time()

    payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": True
    }

    response = requests.post(OLLAMA_LLM_URL, json=payload, stream=True)

    full_answer = ""
    for line in response.iter_lines():
        if not line:
            continue
        try:
            data = json.loads(line.decode("utf-8"))
            if "response" in data:
                full_answer += data["response"]
        except:
            pass  # ignore malformed partial lines

    generation_time = time.time() - t0

    return full_answer.strip(), generation_time


def main():
    print("\n--- Hybrid RAG Query System ---\n")
    question = input("Enter your question: ")

    chunks, retrieval_time = search(question)

    context = "\n\n---\n\n".join(c["text"] for c in chunks)
    print("\nRetrieved Chunks (Debug Mode):\n")
    for c in chunks:
        print(f"Page: {c['page']}  |  Chapter: {c['chapter']}")
        print(c["text"][:250])
        print("------------------------------------------------\n")

    answer, generation_time = ask_llm(question, context)

    print("\n-------------------------")
    print("Answer:\n")
    print(answer)
    print("\nRetrieval Latency:", retrieval_time, "seconds")
    print("Generation Latency:", generation_time, "seconds")
    print("-------------------------\n")


if __name__ == "__main__":
    main()
