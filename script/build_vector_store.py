
import os
import pickle
from langchain.schema import Document
from pypdf import PdfReader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ================= CONFIG ==================

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

BOOKS = [
    {
        "pdf_path": "../book/book.pdf",
        "book_name": "Class 6 Maharashtra Maths (Hindi)",
        "book_class": "6",
        "book_subject": "Mathematics",
        "language": "hindi",
        "output_folder": "../new_vector_store/book"
    },
    {
        "pdf_path": "../book/book1.pdf",
        "book_name": "Class 6 Science (English)",
        "book_class": "6",
        "book_subject": "Science",
        "language": "english",
        "output_folder": "../new_vector_store/book1"
    },
    {
        "pdf_path": "../book/book2.pdf",
        "book_name": "Class 7 Maths (English)",
        "book_class": "7",
        "book_subject": "Mathematics",
        "language": "english",
        "output_folder": "../new_vector_store/book2"
    },
]

# ===========================================


def extract_topics_from_pdf_dynamic(pdf_path, language="auto"):
    """
    Extracts chapters/topics dynamically from PDF content.
    Works for both Hindi & English.
    Returns a list of tuples: (topic_title, content)
    """
    reader = PdfReader(pdf_path)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    lines = full_text.splitlines()
    topics = []
    current_title = None
    current_content = []

    for line in lines:
        line_strip = line.strip()
        if not line_strip:
            continue

        # --------------------------------------------
        # DETECT CHAPTER / TOPIC TITLES
        # --------------------------------------------
        is_title = False

        # 1️⃣ Detect titles like "1 Sources of History"
        if line_strip[0].isdigit() and " " in line_strip:
            is_title = True

        # 2️⃣ Detect Hindi chapter titles
        if language.lower() == "hindi":
            if line_strip.startswith(("अध्याय", "पाठ", "बिभाग")):
                is_title = True

        # 3️⃣ Detect English chapter titles by keywords
        if language.lower() == "english":
            if line_strip.lower().startswith(("chapter", "unit", "lesson")):
                is_title = True

        # 4️⃣ Detect UPPERCASE topic titles (common in English textbooks)
        if line_strip.isupper() and 2 <= len(line_strip.split()) <= 7:
            is_title = True

        # --------------------------------------------

        if is_title:
            if current_title and current_content:
                topics.append((current_title, "\n".join(current_content).strip()))

            current_title = line_strip
            current_content = []
        else:
            current_content.append(line_strip)

    # Add last topic
    if current_title and current_content:
        topics.append((current_title, "\n".join(current_content).strip()))

    # Fallback: no topics detected → treat whole pdf as one topic
    if not topics and full_text.strip():
        topics.append(("Full Book", full_text.strip()))

    return topics


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    i = 0

    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap

    return chunks


def create_vector_store(topics, book_name, book_class, book_subject, output_folder):
    """Create Chroma vector store"""
    if not topics:
        print(f"No topics detected for '{book_name}', skipping.\n")
        return

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    docs = []
    metadatas = []

    for topic_title, topic_text in topics:
        chunks = chunk_text(topic_text)

        for chunk in chunks:
            metadata = {
                "book_name": book_name,
                "class": book_class,
                "subject": book_subject,
                "topic": topic_title
            }

            docs.append(Document(page_content=chunk, metadata=metadata))
            metadatas.append(metadata)

    print(f"Total chunks created: {len(docs)}")

    # Create folder
    os.makedirs(output_folder, exist_ok=True)

    # Build Chroma vector store
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embedding_model,
        persist_directory=output_folder
    )

    # Save for reference
    with open(os.path.join(output_folder, "docs.pkl"), "wb") as f:
        pickle.dump(docs, f)
    with open(os.path.join(output_folder, "metadata.pkl"), "wb") as f:
        pickle.dump(metadatas, f)

    print(f"Vector store for '{book_name}' created at: {output_folder}/\n")


# ================= MAIN ==================

if __name__ == "__main__":
    for book in BOOKS:
        pdf_path = book["pdf_path"]
        book_name = book["book_name"]
        book_class = book["book_class"]
        book_subject = book["book_subject"]
        language = book["language"]
        output_folder = book["output_folder"]

        if not os.path.exists(pdf_path):
            print(f"❌ PDF not found: {pdf_path}")
            continue

        print(f"\n📘 Processing: {book_name}")
        topics = extract_topics_from_pdf_dynamic(pdf_path, language)

        print(f"Detected {len(topics)} topics.")
        create_vector_store(topics, book_name, book_class, book_subject, output_folder)
