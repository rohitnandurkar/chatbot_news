# Hindi Newspaper Chatbot

This project reads a scanned Hindi newspaper PDF and lets users ask questions about it in a Streamlit web app.

## Setup

Install system tools:

```bash
brew install tesseract poppler ollama
```

Install Python packages:

```bash
python3 -m pip install -r requirements.txt
```

Download the local AI model:

```bash
ollama pull llama3
```

For faster answers on slower machines, use a smaller Ollama model:

```bash
ollama pull llama3.2:3b
```

## Run

Start Ollama in one terminal:

```bash
ollama serve
```

In another terminal, ingest the PDF once:

```bash
python3 db/ingest.py
```

Start the app:

```bash
python3 -m streamlit run db/app.py
```

Open the URL shown by Streamlit, usually:

```text
http://localhost:8501
```

## Faster Answer Mode

The app has two answer modes:

- `Fast`: returns the most relevant PDF passage directly. This is best for demos and usually responds in 1-2 seconds after the first model load.
- `Detailed AI`: sends the PDF passage to Ollama and generates a polished answer. This is more natural, but slower.

If `llama3` is slow, start Streamlit with the smaller model:

```bash
OLLAMA_MODEL=llama3.2:3b python3 -m streamlit run db/app.py
```

You can also reduce the amount of PDF context sent to the model:

```bash
CHATBOT_AI_N_RESULTS=3 CHATBOT_AI_EVIDENCE_CHARS=700 python3 -m streamlit run db/app.py
```

The app preloads the embedding model when Streamlit starts. The first page load may take a little longer, but questions are faster after the app shows `Ready`.

## Optional Future Features

The reviewed GitHub projects are useful as inspiration, but they solve different problems:

- TalkingGaussian is for 3D talking-head video generation.
- Bert-VITS2 is for multilingual text-to-speech.

For a lightweight client delivery, they should not be added directly because they require large models and extra GPU-oriented setup. A practical future upgrade would be adding audio answers with a smaller text-to-speech system, separate from the fast PDF search path.

## Notes

- Run `db/ingest.py` again whenever the PDF changes.
- The PDF text is stored locally in `db/chroma_store`.
- Answers are generated from the PDF context only.
