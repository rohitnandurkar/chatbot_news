import os
import re
from functools import lru_cache
from pathlib import Path

import chromadb
import requests
from sentence_transformers import SentenceTransformer

DB_PATH = Path(__file__).resolve().parent / "chroma_store"
OLLAMA_URL = "http://localhost:11434/api/generate"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
N_RESULTS = int(os.getenv("CHATBOT_N_RESULTS", "2"))
AI_N_RESULTS = int(os.getenv("CHATBOT_AI_N_RESULTS", "4"))
FAST_ANSWER_CHARS = int(os.getenv("CHATBOT_FAST_ANSWER_CHARS", "700"))
AI_EVIDENCE_CHARS = int(os.getenv("CHATBOT_AI_EVIDENCE_CHARS", "900"))
STOPWORDS = {
    "what", "which", "who", "when", "where", "why", "how", "the", "is", "are",
    "was", "were", "will", "from", "about", "give", "tell", "me", "in", "of",
    "to", "for", "and", "का", "की", "के", "में", "से", "को", "पर", "है", "हैं",
    "क्या", "कौन", "कब", "कहाँ", "किस", "लिए", "ने", "और"
}


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection("news")


def warmup():
    collection = get_collection()
    get_model().encode("warmup", normalize_embeddings=True)
    return collection.count()


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def query_terms(query):
    terms = re.findall(r"[\w\u0900-\u097F]+", query.lower())
    return {term for term in terms if len(term) > 1 and term not in STOPWORDS}


def split_sentences(text):
    sentences = re.split(r"(?<=[।.!?])\s+", clean_text(text))
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 20]


def score_sentence(sentence, terms):
    lowered = sentence.lower()
    return sum(1 for term in terms if term in lowered)


def format_fast_answer(query, documents):
    terms = query_terms(query)
    sentences = []

    for document in documents:
        sentences.extend(split_sentences(document))

    if not sentences:
        return clean_text(" ".join(documents))[:FAST_ANSWER_CHARS]

    if terms:
        ranked = sorted(
            enumerate(sentences),
            key=lambda item: (score_sentence(item[1], terms), -item[0]),
            reverse=True
        )
        selected = [sentence for _, sentence in ranked[:2] if score_sentence(sentence, terms) > 0]
    else:
        selected = sentences[:2]

    if not selected:
        selected = sentences[:2]

    answer = " ".join(selected)
    return answer[:FAST_ANSWER_CHARS].strip()


def format_ai_evidence(query, documents):
    terms = query_terms(query)
    sentences = []

    for document in documents:
        sentences.extend(split_sentences(document))

    if not sentences:
        return clean_text(" ".join(documents))[:AI_EVIDENCE_CHARS]

    if terms:
        ranked = sorted(
            enumerate(sentences),
            key=lambda item: (score_sentence(item[1], terms), -item[0]),
            reverse=True
        )
        selected = [sentence for _, sentence in ranked[:4] if score_sentence(sentence, terms) > 0]
    else:
        selected = sentences[:4]

    if not selected:
        selected = sentences[:3]

    return " ".join(selected)[:AI_EVIDENCE_CHARS].strip()


def build_fast_answer(query, results):
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return "No matching information found in the PDF."

    best_text = format_fast_answer(query, documents)
    page = metadatas[0].get("page") if metadatas and metadatas[0] else None

    if page:
        return f"{best_text}\n\nSource: page {page}"

    return best_text


@lru_cache(maxsize=128)
def ask_question(query, mode="fast"):
    query = query.strip()
    if not query:
        return ""

    collection = get_collection()
    if collection.count() == 0:
        return "No PDF data found. Please run `python3 db/ingest.py` first."

    query_embedding = get_model().encode(query, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=N_RESULTS if mode == "fast" else AI_N_RESULTS
    )

    if mode == "fast":
        return build_fast_answer(query, results)

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    evidence = format_ai_evidence(query, documents)
    pages = sorted({
        metadata.get("page")
        for metadata in metadatas
        if metadata and metadata.get("page")
    })
    source_text = f"Source pages: {', '.join(map(str, pages[:3]))}" if pages else ""

    prompt = f"""
You are answering questions about a Hindi newspaper PDF.
Use only the evidence below. Do not use outside knowledge.
The OCR text may contain spelling mistakes, so focus on the main meaning.
Give a direct answer in 1-2 short sentences.
Do not repeat the full evidence.
If the answer is not clearly present, say: "The PDF does not contain this information."
Answer in the same language as the user's question.

Evidence:
{evidence}

{source_text}

User question:
{query}

Final answer:
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0.2,
                    "num_predict": 60,
                    "num_ctx": 1024
                }
            },
            timeout=120
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"Ollama is not responding. Start it with `ollama serve`. Details: {exc}"

    return response.json().get("response", "").strip()
