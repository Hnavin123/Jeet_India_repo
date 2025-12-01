# check_vector_store.py

import os
from collections import defaultdict
from langchain_community.vectorstores import Chroma

# ============== CONFIG ==============
VECTOR_STORE_PATH = "../vector_store"
# ====================================

def main():
    if not os.path.exists(VECTOR_STORE_PATH):
        print(f"Vector store not found at: {VECTOR_STORE_PATH}")
        return

    # Load Chroma vector store
    vector_store = Chroma(persist_directory=VECTOR_STORE_PATH, embedding_function=None)

    # Retrieve metadata for all stored documents
    all_docs = vector_store.get(include=["metadatas"])
    metadatas = all_docs["metadatas"]

    if not metadatas:
        print("No documents found in the vector store!")
        return

    # Count number of chunks/vectors per topic
    topic_count = defaultdict(int)
    for meta in metadatas:
        topic_count[meta.get("topic", "Unknown")] += 1

    print(f"Total vectors stored: {len(metadatas)}")
    print("\nVectors per topic/chapter:")

    for topic, count in topic_count.items():
        warning = "⚠️ 0 vectors!" if count == 0 else ""
        print(f" - {topic}: {count} chunks {warning}")

if __name__ == "__main__":
    main()
