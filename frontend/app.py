import html
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Chat with your documents", page_icon="📄", layout="centered")

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 820px;}

    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #ec4899 100%);
        color: #fff; padding: 1.6rem 1.8rem; border-radius: 18px;
        margin-bottom: 1.4rem; box-shadow: 0 10px 30px rgba(99,102,241,.25);
    }
    .hero h1 {margin: 0; font-size: 1.9rem; font-weight: 700; color: #fff; padding: 0;}
    .hero p {margin: .3rem 0 0; opacity: .9; font-size: .98rem;}
    .doc-pill {
        display: inline-block; margin-top: .8rem; padding: .25rem .8rem;
        background: rgba(255,255,255,.2); border-radius: 999px;
        font-size: .82rem; backdrop-filter: blur(4px);
    }

    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        background: #fff; border: 1px solid #e2e8f0; border-radius: 16px;
        padding: 1rem 1.1rem; margin-bottom: .8rem;
        box-shadow: 0 1px 3px rgba(15,23,42,.05);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #eef2ff; border-color: #c7d2fe;
    }

    /* Source cards */
    .source-card {
        border-left: 3px solid #6366f1; background: #f8fafc;
        padding: .6rem .9rem; border-radius: 8px; margin-bottom: .6rem;
    }
    .source-card .meta {font-weight: 600; font-size: .85rem; color: #4338ca;}
    .source-card .snippet {font-size: .82rem; color: #475569; margin-top: .25rem;}

    /* Empty state */
    .empty {text-align: center; padding: 2.5rem 1rem; color: #64748b;}
    .empty .icon {font-size: 3rem;}
    .empty h3 {color: #1e293b; margin: .4rem 0;}

    /* Sidebar + inputs */
    [data-testid="stSidebar"] {border-right: 1px solid #e2e8f0;}
    [data-testid="stSidebar"] h2 {font-size: 1rem; text-transform: uppercase;
        letter-spacing: .05em; color: #6366f1;}
    .stButton > button {border-radius: 10px; font-weight: 600;}
    [data-testid="stChatInput"] {border-radius: 14px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Small helpers that talk to the FastAPI backend
# --------------------------------------------------

def get_documents():
    try:
        response = requests.get(f"{API_URL}/documents", timeout=10)
        response.raise_for_status()
        return response.json()["documents"]
    except requests.RequestException:
        return None          # None = backend not reachable


def upload_pdf(uploaded_file):
    response = requests.post(
        f"{API_URL}/upload",
        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
        timeout=300,
    )
    if response.ok:
        return response.json(), None
    try:
        return None, response.json().get("detail", response.text)
    except ValueError:
        return None, response.text


def ask_question(question, source):
    response = requests.post(
        f"{API_URL}/ask",
        json={"question": question, "source": source},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


# --------------------------------------------------
# Sidebar: upload a PDF and choose which one to chat with
# --------------------------------------------------

documents = get_documents()

if documents is None:
    st.error(
        f"Cannot reach the backend at {API_URL}. Start it with:\n\n"
        "`uvicorn backend.main:app --reload`"
    )
    st.stop()

with st.sidebar:
    st.header("📤 Upload")
    uploaded = st.file_uploader("Choose a PDF", type="pdf", label_visibility="collapsed")

    if uploaded and st.button("Process PDF", type="primary"):
        with st.spinner("Reading, chunking and embedding..."):
            result, error = upload_pdf(uploaded)

        if error:
            st.error(error)
        else:
            st.success(f"{result['filename']}: {result['chunks']} chunks stored")
            st.session_state["selected"] = result["filename"]
            st.session_state["messages"] = []
            st.rerun()

    st.header("📚 Document")
    if documents:
        default = st.session_state.get("selected")
        index = documents.index(default) if default in documents else 0
        selected = st.selectbox("Ask questions about:", documents, index=index)
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()
    else:
        selected = None
        st.info("No documents yet. Upload one above.")

st.markdown(
    f"""
    <div class="hero">
        <h1>📄 Chat with your documents</h1>
        <p>Ask questions and get answers grounded in your document, with sources.</p>
        {f'<span class="doc-pill">📎 {html.escape(selected)}</span>' if selected else ''}
    </div>
    """,
    unsafe_allow_html=True,
)

# Start a fresh chat when the user switches documents
st.session_state.setdefault("messages", [])
if st.session_state.get("chat_for") != selected:
    st.session_state["chat_for"] = selected
    st.session_state["messages"] = []


# --------------------------------------------------
# Chat area
# --------------------------------------------------

def show_verification(verification):
    if not verification:
        return

    failed = [c for c in verification["claims"] if c["supported"] is False]
    unchecked = [c for c in verification["claims"] if c["supported"] is None]

    if failed:
        lines = []
        for c in failed:
            reason = (
                f" (not found in the source: {', '.join(c['missing'])})"
                if c["missing"] else ""
            )
            lines.append(f"- {c['sentence']}{reason}")
        st.warning("⚠️ These claims are NOT supported by the cited source:\n\n" + "\n".join(lines))
    elif verification["all_supported"]:
        st.caption("✅ Every cited claim was checked against its source.")

    if unchecked:
        st.caption("ℹ️ Some claims could not be verified.")
    if verification["uncited"]:
        st.caption(f"ℹ️ {len(verification['uncited'])} statement(s) in this answer have no citation.")


def show_sources(sources):
    # Show only the chunks the answer really cited (all, if none were)
    cited = [s for s in sources if s.get("cited")]
    shown = cited or sources
    label = "Cited sources" if cited else "Sources"

    with st.expander(f"📎 {label} ({len(shown)})"):
        for position, s in enumerate(shown, start=1):
            i = s.get("id", position)
            text = s["text"]
            snippet = html.escape(text[:300] + ("…" if len(text) > 300 else ""))
            st.markdown(
                f'<div class="source-card">'
                f'<div class="meta">[{i}] {html.escape(str(s["source"]))} · page {html.escape(str(s["page"]))}</div>'
                f'<div class="snippet">{snippet}</div></div>',
                unsafe_allow_html=True,
            )


AVATARS = {"user": "🧑", "assistant": "✨"}

for message in st.session_state["messages"]:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        show_verification(message.get("verification"))
        if message.get("sources"):
            show_sources(message["sources"])

if selected is None:
    st.markdown(
        '<div class="empty"><div class="icon">📥</div><h3>No document selected</h3>'
        "<p>Upload a PDF from the sidebar to start chatting.</p></div>",
        unsafe_allow_html=True,
    )
else:
    if not st.session_state["messages"]:
        st.markdown(
            '<div class="empty"><div class="icon">💬</div><h3>Ask anything</h3>'
            "<p>Try “Summarize this document” or “What are the key takeaways?”</p></div>",
            unsafe_allow_html=True,
        )

if selected and (prompt := st.chat_input(f"Ask something about {selected}")):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Thinking..."):
            try:
                result = ask_question(prompt, selected)
            except requests.RequestException as error:
                result = {"answer": f"Something went wrong: {error}", "sources": []}

        st.markdown(result["answer"])
        show_verification(result.get("verification"))
        if result["sources"]:
            show_sources(result["sources"])

    st.session_state["messages"].append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "verification": result.get("verification"),
    })
