import pytesseract
from pdf2image import convert_from_path
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import re

# Create DB
DB_PATH = Path(__file__).resolve().parent / "chroma_store"
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_or_create_collection("news")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def get_model():
    return SentenceTransformer(EMBEDDING_MODEL)

def chunk_text(text, max_size=900, min_size=250):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    if len(paragraphs) <= 1:
        paragraphs = [
            re.sub(r"\s+", " ", line).strip()
            for line in text.splitlines()
            if len(line.strip()) > 20
        ]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_size:
            if current:
                chunks.append(current)
                current = ""

            sentences = re.split(r"(?<=[।.!?])\s+", paragraph)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue

                if len(sentence) > max_size:
                    chunks.extend(
                        sentence[i:i + max_size].strip()
                        for i in range(0, len(sentence), max_size)
                        if sentence[i:i + max_size].strip()
                    )
                elif chunks and len(chunks[-1]) < min_size:
                    chunks[-1] = f"{chunks[-1]} {sentence}".strip()
                else:
                    chunks.append(sentence)
            continue

        candidate = f"{current} {paragraph}".strip()
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks

def ingest_pdf(pdf_path):
    model = get_model()

    print("📄 Converting PDF to images...")
    images = convert_from_path(
        pdf_path,
        dpi=150,
        grayscale=True,
        thread_count=4
    )

    for i, img in enumerate(images):
        print(f"🔍 OCR page {i}...")

        text = pytesseract.image_to_string(img, lang="hin")

        chunks = chunk_text(text)
        if not chunks:
            continue

        embeddings = model.encode(chunks, normalize_embeddings=True).tolist()
        ids = [f"page_{i}_chunk_{k}" for k in range(len(chunks))]
        metadatas = [{"page": i + 1} for _ in chunks]

        collection.upsert(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas
        )

    print("✅ Ingestion complete!")

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    ingest_pdf(project_root / "data" / "sample.pdf")
