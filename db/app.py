import streamlit as st
from chatbot import ask_question, warmup

st.set_page_config(
    page_title="Hindi Newspaper Chatbot",
    page_icon="📰",
    layout="centered"
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
    }
    .app-title {
        font-size: 2.25rem;
        font-weight: 750;
        margin-bottom: 0.25rem;
    }
    .app-subtitle {
        color: #5f6368;
        font-size: 1.02rem;
        margin-bottom: 1.25rem;
    }
    .status-box {
        border: 1px solid #e6e8eb;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        background: #fbfcfd;
        margin-bottom: 1rem;
    }
    .answer-box {
        border-left: 4px solid #2f80ed;
        background: #f7fbff;
        color: #111827;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        line-height: 1.55;
        white-space: pre-wrap;
    }
    .example-chip {
        display: inline-block;
        padding: 0.35rem 0.6rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        border: 1px solid #d8dee6;
        border-radius: 999px;
        color: #333;
        background: white;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="app-title">Hindi Newspaper Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Ask questions from the ingested newspaper PDF in Hindi or English.</div>',
    unsafe_allow_html=True
)

@st.cache_resource
def prepare_chatbot():
    return warmup()

with st.spinner("Preparing chatbot..."):
    document_count = prepare_chatbot()

with st.sidebar:
    st.header("Status")
    if document_count == 0:
        st.error("No PDF data found")
        st.code("python3 db/ingest.py")
    else:
        st.success("Ready")
        st.metric("Indexed chunks", document_count)

    st.header("Modes")
    st.write("**Fast**: quickest answer from PDF text.")
    st.write("**Detailed AI**: polished answer using Ollama.")

if "history" not in st.session_state:
    st.session_state.history = []

if "example_query" not in st.session_state:
    st.session_state.example_query = ""

if st.session_state.history:
    st.divider()
    st.subheader("Conversation")
    for item in reversed(st.session_state.history):
        with st.chat_message("user"):
            st.write(item["question"])
            st.caption(f"Mode: {item['mode']}")
        with st.chat_message("assistant"):
            st.markdown(
                f'<div class="answer-box">{item["answer"]}</div>',
                unsafe_allow_html=True
            )
else:
    st.info("Start by asking a question from the newspaper PDF.")

st.divider()

examples = [
    "Which international cities will get flights from Raipur?",
    "रायपुर से किन अंतरराष्ट्रीय शहरों के लिए फ्लाइट शुरू होगी?",
    "How many members did Chhattisgarh BJP make?",
    "रबी सीजन में धान बोआई पर मुख्यमंत्री ने क्या कहा?"
]

with st.expander("Sample questions", expanded=not st.session_state.history):
    example_cols = st.columns(2)
    for index, example in enumerate(examples):
        with example_cols[index % 2]:
            if st.button(example, use_container_width=True):
                st.session_state.example_query = example

with st.form("question_form"):
    query = st.text_input(
        "Ask your question",
        value=st.session_state.example_query,
        placeholder="Type your question here..."
    )
    answer_mode = st.radio(
        "Answer mode",
        ["Fast", "Detailed AI"],
        horizontal=True,
        help="Fast returns the best PDF passage in 1-2 seconds. Detailed AI uses Ollama and is slower."
    )
    submitted = st.form_submit_button("Ask", use_container_width=True)

if submitted and query.strip():
    mode = "fast" if answer_mode == "Fast" else "ai"
    spinner_text = "Searching PDF..." if mode == "fast" else "Searching PDF and preparing AI answer..."
    with st.spinner(spinner_text):
        answer = ask_question(query, mode)
    st.session_state.history.append(
        {
            "question": query,
            "answer": answer,
            "mode": answer_mode
        }
    )
    st.session_state.example_query = ""
    st.rerun()
