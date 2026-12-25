import fitz
import streamlit as st
from rag_pipeline import (
    build_faiss_index,
    build_llm_handoff_packet,
    extract_and_chunk_pdf,
    extract_matched_pages_pdf,
    load_embedder,
    render_pdf_page_image,
    retrieve_top_chunks,
)

st.set_page_config(page_title="PDF Slicer & Smart Prompt Handoff", layout="wide")
st.title("PDF Slicer & Smart Prompt Handoff")
st.caption("Slice large PDFs down to only the pages that match your question, and get a ready-to-paste prompt for any LLM.")


@st.cache_resource
def get_cached_embedder():
    return load_embedder()


def _fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def _get_pdf_page_count(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return len(doc)
    finally:
        doc.close()


STRICTNESS_MAP = {
    "Strict (exact matches only)": 1.05,
    "Balanced (recommended)": 1.25,
    "Broad (more context)": 1.45,
}

with st.sidebar:
    st.header("1. Upload PDF")
    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])

    total_pages = None
    if uploaded_pdf is not None:
        file_key = f"{uploaded_pdf.name}_{uploaded_pdf.size}"
        if st.session_state.get("page_count_key") != file_key:
            st.session_state["total_pages"] = _get_pdf_page_count(uploaded_pdf.getvalue())
            st.session_state["page_count_key"] = file_key
        total_pages = st.session_state["total_pages"]

    max_extract = max(1, total_pages // 2) if total_pages else 8

    st.header("2. Prompt Options")
    strict_only = st.checkbox(
        "Strict PDF only (no outside knowledge)",
        value=False,
    )
    include_excerpts = st.checkbox(
        "Include extracted text in prompt",
        value=False,
        help="Useful if your LLM does not support PDF file uploads. Keep unchecked for large page counts.",
    )

    with st.expander("Advanced Settings"):
        if max_extract == 1:
            top_k = 1
            st.caption("Max pages to extract: 1 (50% limit)")
        else:
            default_k = min(4, max_extract)
            top_k = st.slider(
                f"Max pages to extract (up to 50% = {max_extract})",
                min_value=1,
                max_value=max_extract,
                value=default_k,
            )
        strictness_label = st.select_slider(
            "Match strictness",
            options=list(STRICTNESS_MAP.keys()),
            value="Balanced (recommended)",
            help="Controls how closely a page must match your query to be included.",
        )
        max_distance = STRICTNESS_MAP[strictness_label]

if uploaded_pdf is None:
    st.info("Upload a PDF from the left sidebar to slice out only the relevant pages.")
    st.stop()

embedder = get_cached_embedder()

file_key = f"{uploaded_pdf.name}_{uploaded_pdf.size}"
if st.session_state.get("file_key") != file_key:
    with st.spinner("Indexing PDF locally with FAISS..."):
        pdf_bytes = uploaded_pdf.getvalue()
        chunks = extract_and_chunk_pdf(uploaded_pdf)
        if not chunks:
            st.error("No readable text found in this PDF (it may be a scanned image).")
            st.stop()
        index = build_faiss_index(chunks, embedder)
        st.session_state["file_key"] = file_key
        st.session_state["pdf_bytes"] = pdf_bytes
        st.session_state["chunks"] = chunks
        st.session_state["index"] = index

st.success(
    f"Ready: indexed {len(st.session_state['chunks'])} chunks across **{total_pages} pages** "
    f"from **{uploaded_pdf.name}** ({_fmt_size(len(st.session_state['pdf_bytes']))})."
)

query = st.text_input(
    "What do you want to ask about this PDF?",
    placeholder="e.g., Compare a Decoder and a Demultiplexer",
)
if st.button("Slice PDF & Build Prompt", type="primary") and query.strip():
    retrieved = retrieve_top_chunks(
        query=query.strip(),
        index=st.session_state["index"],
        chunks=st.session_state["chunks"],
        embedder=embedder,
        top_k=top_k,
        max_distance=max_distance,
    )
    packet = build_llm_handoff_packet(
        query=query.strip(),
        retrieved_chunks=retrieved,
        doc_name=uploaded_pdf.name,
        strict_only=strict_only,
        include_excerpts=include_excerpts,
    )

    if not packet["found"]:
        st.warning(packet["message"])
        st.stop()

    orig_size = len(st.session_state["pdf_bytes"])
    mini_pdf_bytes = extract_matched_pages_pdf(st.session_state["pdf_bytes"], packet["pages"])
    mini_size = len(mini_pdf_bytes)
    saved_pct = max(0.0, (1 - mini_size / orig_size) * 100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original PDF", _fmt_size(orig_size))
    c2.metric("Mini-PDF Size", _fmt_size(mini_size), f"-{saved_pct:.1f}%")
    c3.metric("Matched Pages", len(packet["pages"]))
    c4.metric("Prompt Mode", packet["intent"].upper())

    base_name = uploaded_pdf.name.rsplit(".", 1)[0]
    page_tag = "_".join(str(p) for p in packet["pages"])

    st.download_button(
        label=f"Download Mini-PDF ({len(packet['pages'])} page{'s' if len(packet['pages']) > 1 else ''} — {_fmt_size(mini_size)})",
        data=mini_pdf_bytes,
        file_name=f"{base_name}_pages_{page_tag}.pdf",
        mime="application/pdf",
        type="primary",
    )

    st.subheader("Copy & Paste Prompt Into Any LLM")
    st.code(packet["prompt"], language="text")

    with st.expander("Preview Matched Pages"):
        for p in packet["pages"]:
            img_bytes = render_pdf_page_image(st.session_state["pdf_bytes"], p)
            st.image(img_bytes, caption=f"Page {p}", use_container_width=True)
