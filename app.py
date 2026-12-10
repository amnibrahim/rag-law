"""Task 6: Streamlit UI for RAG Law.

Run:  uv run streamlit run app.py
Chat with the agent; every verdict the answer cites gets a card with a button
that opens the original verdict in a wide dialog.
"""
import html
import os
import re
import uuid

from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from agent_lc import run_llm

load_dotenv()

# ---- settings ----
VERDICTS = "verdicts"   # Qdrant collection with the full verdict text (from embed_index.py)
MAX_HISTORY = 12        # last 12 messages (6 turns) are sent to the model
MAX_QUESTIONS = 10      # questions per browser session
AVATARS = {"user": ":material/person:", "assistant": ":material/gavel:"}  # plain icons keep the theme black and white

# ------------------------------------------------------- TAB ICON

# st.set_page_config(page_title="RAG Law", page_icon="👩‍⚖️")
# st.set_page_config(page_title="RAG Law", page_icon=str(Path(__file__).parent / "assets" / "balance.png"))
from PIL import Image, ImageDraw

icon = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
draw = ImageDraw.Draw(icon)

slate = "#64748B"
blue = "#7098B8"

# Balance structure
draw.rectangle((8, 17, 55, 22), fill=slate)
draw.rectangle((29, 23, 34, 48), fill=slate)
draw.rectangle((18, 49, 45, 54), fill=slate)

# Balance weights
draw.rectangle((8, 28, 24, 38), fill=blue)
draw.rectangle((39, 28, 55, 38), fill=blue)

st.set_page_config(page_title="RAG Law", page_icon=icon)

# -------------------------------------------------------

st.markdown("""
<style>
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid="stChatMessageAvatarCustom"] {
    background-color: #527896 !important;
    border-color: #527896 !important;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid="stChatMessageAvatarCustom"] * {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_qdrant():
    return QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60)


@st.cache_data(show_spinner=False, max_entries=20)
def fetch_verdict(doc_id):
    """Full text of one verdict (point id = uuid5 of the doc id, as built in embed_index.py)."""
    vid = str(uuid.uuid5(uuid.NAMESPACE_URL, "verdict|" + doc_id))
    points = get_qdrant().retrieve(VERDICTS, ids=[vid], with_payload=True)
    return points[0].payload if points else None


def md_escape(text):
    """Stop Streamlit from reading dataset text as markdown, math ($) or :emoji:."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>$~:])", r"\\\1", text)


def pretty_court(slug):
    return " ".join(w.upper() if w in ("pn", "pt", "ma") else w.capitalize() for w in slug.split("-"))


def find_snippet(sections, d):
    """Find the cited snippet in the original text. Returns (section, start, end) or None.
    The snippet is indexed text (whitespace joined, duplicate lines removed), so words are matched
    with any whitespace between them. The last word may be cut off, so it is dropped; if a removed
    duplicate line breaks the match, a shorter start of the snippet is tried."""
    words = d["snippet"].split()[:-1]
    names = sorted(sections, key=lambda n: n != d["section"])  # the cited section first
    for n in sorted({len(words), 20, 10}, reverse=True):
        if not 5 <= n <= len(words):
            continue
        pattern = r"\s+".join(re.escape(w) for w in words[:n])
        for name in names:
            m = re.search(pattern, sections[name])
            if m:
                return name, m.start(), m.end()
    return None


def marked(text, start, end):
    """HTML of `text` with text[start:end] highlighted; line breaks are kept."""
    return ('<div style="white-space: pre-wrap">' + html.escape(text[:start]) + "<mark>"
            + html.escape(text[start:end]) + "</mark>" + html.escape(text[end:]) + "</div>")


@st.dialog("Putusan", width="large")
def show_verdict(d):
    v = fetch_verdict(d["doc_id"])
    if v is None:
        st.warning("Teks putusan tidak ditemukan.")
        return
    st.markdown(f"**{v['case_number'] or 'Nomor tidak diketahui'}** · {pretty_court(v['lembaga_peradilan'])} · {v['year']}")
    st.caption(f"{v['sub_klasifikasi'].replace('-', ' ')} · putusan: {d['sentence']}")
    st.caption("Teks asli dari dataset: huruf kecil dan tanpa tanda baca. Cuplikan yang dikutip ditandai kuning.")
    hit = find_snippet(v["sections"], d)
    if hit:
        name, start, end = hit
        text = v["sections"][name]
        a, b = max(0, start - 400), min(len(text), end + 400)
        st.markdown("**Cuplikan dalam konteks**")
        st.html(marked(text[a:b], start - a, end - a))  # short view, so the match is visible without scrolling
    else:
        st.caption("Cuplikan tidak ditemukan persis di teks asli (teks terindeks sudah dinormalisasi).")
    open_section = hit[0] if hit else ("amar_putusan" if d["section"] == "case_card" else d["section"])
    for name, text in v["sections"].items():
        with st.expander(name.replace("_", " ").capitalize(), expanded=(name == open_section)):
            if hit and name == hit[0]:
                st.html(marked(text, hit[1], hit[2]))
            else:
                st.text(text.strip())


def render_documents(docs, msg_idx):
    """One card per cited verdict, with a button to open the original."""
    st.markdown("**Putusan yang dikutip**")
    for d in docs:
        with st.container(border=True):
            st.markdown(f"**[{d['n']}] {d['case_number'] or 'Nomor tidak diketahui'}** · "
                        f"{pretty_court(d['court'])} · {d['year']}")
            st.caption(f"{d['sub_klasifikasi'].replace('-', ' ')} · putusan: {d['sentence']} · "
                       f"bagian: {d['section'].replace('_', ' ')}")
            st.markdown("> " + md_escape(d["snippet"]) + "…")  # quote of the indexed text, cut at 300 characters
            if st.button("Buka putusan", key=f"open_{msg_idx}_{d['n']}"):
                show_verdict(d)


# ---- sidebar ----
with st.sidebar:
    st.header("RAG Law")
    st.write("Cari dan eksplorasi putusan perkara pidana di Indonesia.")
    if st.button("Hapus percakapan", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Pertanyaan tersisa: {MAX_QUESTIONS - st.session_state.get('asked', 0)}/{MAX_QUESTIONS}")
    # st.caption("Catatan: RAG Law hanya memberikan putusan pidana, bukan perkara perdata.")
    # st.caption("Dataset: indo-law (Nuranti, Yulianti & Husin, 2022, *Computers* 11(6), 88). "
    #            "[github.com/ir-nlp-csui/indo-law](https://github.com/ir-nlp-csui/indo-law)")
    st.divider()

    # footer on left sidebar
    # st.caption("[Email](mailto:amn.ibrahim3@gmail.com) | [LinkedIn](https://www.linkedin.com/in/muhammad-ibra/) | [GitHub](https://github.com/amnibrahim/rag-law) | [Dataset](https://github.com/ir-nlp-csui/indo-law)")
    # st.caption("[Email](mailto:amn.ibrahim3@gmail.com) | [LinkedIn](https://www.linkedin.com/in/muhammad-ibra/) | [Dataset](https://github.com/ir-nlp-csui/indo-law)")
    st.markdown("""
    <style>
    .footer-links {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        gap: 20px;
        font-size: 14px;
    }
    .footer-links a {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        color: #64748B;
        text-decoration: none;
    }
    .footer-links a:hover {
        color: #7098B8;
        text-decoration: none;
    }
    </style>

    <div class="footer-links">
        <a href="mailto:amn.ibrahim3@gmail.com">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <rect x="3" y="5" width="18" height="14" rx="2"/>
                <path d="m3 6 9 7 9-7"/>
            </svg>
            Email
        </a>
        <a href="https://www.linkedin.com/in/muhammad-ibra/" target="_blank">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <rect x="3" y="3" width="18" height="18" rx="2"/>
                <path d="M8 10v7M8 7v.5M12 17v-7M12 13a3 3 0 0 1 6 0v4"/>
            </svg>
            LinkedIn
        </a>
        <a href="https://github.com/ir-nlp-csui/indo-law" target="_blank">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <ellipse cx="12" cy="5" rx="9" ry="3"/>
                <path d="M3 5v14a9 3 0 0 0 18 0V5M3 12a9 3 0 0 0 18 0"/>
            </svg>
            Dataset
        </a>
    </div>
    """, unsafe_allow_html=True)

    
# ---- chat ----
st.markdown('<h1 style="font-size:32px; padding:0 0 1rem 0">RAG Law</h1>', unsafe_allow_html=True)
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "documents"}], one list per browser session

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        st.markdown(m["content"])
        if m.get("documents"):
            render_documents(m["documents"], i)

EXAMPLES = [
    "Berapa lama hukuman penjara untuk kasus pencurian?",
    "Apa hukuman bagi pelaku judi online?",
    "Apa hukuman bagi pelaku penganiayaan?",
]

def pick_example():
    st.session_state.pending = st.session_state.example  # remember the clicked question
    st.session_state.example = None                      # unselect the bubble

if not st.session_state.messages and "pending" not in st.session_state:
    st.caption("Tanyakan sesuatu atau coba pertanyaan berikut.")
    st.pills("Contoh", EXAMPLES, selection_mode="single", key="example",
             on_change=pick_example, label_visibility="collapsed")

# if question := st.chat_input("Tulis pertanyaan atau kronologi singkat"):
limit_reached = st.session_state.get("asked", 0) >= MAX_QUESTIONS
if limit_reached:
    st.info(f"Batas {MAX_QUESTIONS} pertanyaan untuk sesi ini sudah tercapai.")
typed = st.chat_input("Tanyakan seputar putusan pengadilan...", disabled=limit_reached)
question = st.session_state.pop("pending", None) or typed  # a clicked example, or what the user typed
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages][-MAX_HISTORY:]
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Mencari putusan..."):
                out = run_llm(question, history)
        except Exception as e:
            st.error(f"Terjadi kesalahan saat mencari ({type(e).__name__}). Coba lagi.")
            st.stop()
    st.session_state.asked = st.session_state.get("asked", 0) + 1
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": out["answer"], "documents": out["documents"]})
    st.rerun()  # redraw everything from session state, including the new cards