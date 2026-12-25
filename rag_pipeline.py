import textwrap
import faiss
import fitz
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedder():
    """Load the sentence-transformer embedding model."""
    return SentenceTransformer(EMBED_MODEL_NAME)


def extract_and_chunk_pdf(pdf_file, chunk_size: int = 500, overlap: int = 100):
    """Extract text page-by-page from a PDF and split it into overlapping chunks."""
    reader = PdfReader(pdf_file)
    chunks = []

    for page_idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue

        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(text):
            chunk_text = text[start : start + chunk_size].strip()
            if chunk_text:
                chunks.append({
                    "page": page_idx + 1,
                    "text": chunk_text,
                })
            start += step

    return chunks


def render_pdf_page_image(pdf_bytes: bytes, page_num: int, dpi: int = 150) -> bytes:
    """Render a specific 1-indexed PDF page as PNG bytes."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc.load_page(page_num - 1)
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")
    finally:
        doc.close()


def extract_matched_pages_pdf(pdf_bytes: bytes, pages: list[int]) -> bytes:
    """Extract only matched 1-indexed pages into a compressed Mini-PDF."""
    src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out_doc = fitz.open()
    try:
        for p in sorted(set(pages)):
            if 1 <= p <= len(src_doc):
                out_doc.insert_pdf(src_doc, from_page=p - 1, to_page=p - 1)
        return out_doc.tobytes(garbage=4, deflate=True, clean=True)
    finally:
        out_doc.close()
        src_doc.close()


def build_faiss_index(chunks, embedder):
    """Generate embeddings for all chunks and store them in a FAISS L2 index."""
    texts = [c["text"] for c in chunks]
    vectors = embedder.encode(texts, convert_to_numpy=True).astype("float32")

    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    return index


def _is_near_duplicate(text_a: str, text_b: str, threshold: float = 0.75) -> bool:
    """Detect near-identical slide build-ups using word-level Jaccard similarity."""
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return False
    overlap = len(words_a & words_b) / len(words_a | words_b)
    return overlap >= threshold


def retrieve_top_chunks(
    query: str,
    index,
    chunks,
    embedder,
    top_k: int = 4,
    max_distance: float = 1.25,
):
    """Retrieve top_k distinct chunks that pass the L2 distance threshold."""
    query_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    search_k = min(len(chunks), top_k * 4)
    distances, indices = index.search(query_vec, search_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1 or float(dist) > max_distance:
            continue
        item = chunks[idx]
        if any(_is_near_duplicate(item["text"], r["text"]) for r in results):
            continue
        results.append({
            "page": item["page"],
            "text": item["text"],
            "distance": float(dist),
        })
        if len(results) >= top_k:
            break
    return results


def _detect_query_intent(query: str) -> str:
    """Classify the user's query intent offline using lightweight keyword rules."""
    q = query.lower()
    if any(k in q for k in ("compare", "difference", " vs ", "versus", "contrast")):
        return "compare"
    if any(k in q for k in ("summarize", "summary", "revision", "short notes", "key points", "overview")):
        return "summarize"
    if any(k in q for k in ("quiz", "practice", "questions", "mcq", "problems", "test me")):
        return "practice"
    if any(k in q for k in ("draw", "circuit", "diagram", "schematic", "block diagram", "flowchart", "plot")):
        return "diagram"
    if any(k in q for k in ("equation", "formula", "derive", "derivation", "truth table", "boolean", "expression")):
        return "equation"
    return "explain"


def build_llm_handoff_packet(
    query: str,
    retrieved_chunks,
    doc_name: str,
    strict_only: bool = False,
    include_excerpts: bool = False,
):
    """Build a natural, human-sounding prompt grounded in the matched PDF pages."""
    if not retrieved_chunks:
        return {
            "found": False,
            "intent": None,
            "message": "Not found in the uploaded document.",
            "pages": [],
            "prompt": "",
        }

    clean_query = query.strip().strip("\"'")
    pages = sorted({c["page"] for c in retrieved_chunks})
    page_list = ", ".join(f"Page {p}" for p in pages)
    intent = _detect_query_intent(clean_query)

    if intent == "compare":
        body = (
            f"I've attached the relevant pages ({page_list}) from {doc_name}. "
            f"Could you answer this based on those pages: \"{clean_query}\"? "
            "Please put the key differences in a clean side-by-side table, mention which page each point comes from, "
            "and briefly explain when to use each."
        )
    elif intent == "diagram":
        body = (
            f"I've attached the relevant pages ({page_list}) from {doc_name}. "
            f"Based on these pages, could you help with: \"{clean_query}\"? "
            "Please walk through the structure or circuit clearly, draw a clean diagram if possible, "
            "and cite the page numbers for the exact details from the document."
        )
    elif intent == "equation":
        body = (
            f"I've attached the relevant pages ({page_list}) from {doc_name}. "
            f"Using these pages, could you help with: \"{clean_query}\"? "
            "Please pull the exact equations or truth tables from the slides with page numbers, "
            "explain the derivation step by step, and check it with one quick example."
        )
    elif intent == "practice":
        body = (
            f"I've attached the relevant pages ({page_list}) from {doc_name}. "
            f"Could you help with: \"{clean_query}\"? "
            "Please base the questions strictly on these attached pages and include an answer key at the bottom "
            "with page numbers so I can double-check my work."
        )
    elif intent == "summarize":
        body = (
            f"I've attached the relevant pages ({page_list}) from {doc_name}. "
            f"Could you help with: \"{clean_query}\"? "
            "Please give me concise, exam-ready bullet points covering the key ideas and formulas from these pages, "
            "with page numbers noted."
        )
    else:
        body = (
            f"I've attached the relevant pages ({page_list}) from {doc_name}. "
            f"Based on these pages, could you answer: \"{clean_query}\"? "
            "Please start by quoting the exact supporting lines with their page numbers, "
            "then explain it clearly with an easy example."
        )

    closing = (
        "Please stick strictly to what's in the attached pages—if anything isn't covered there, just let me know."
        if strict_only
        else "Please stay faithful to the attached pages and don't make up citations; if you add any extra intuition for clarity, just mention it's general background."
    )

    handoff_prompt = textwrap.fill(body, width=78) + "\n\n" + textwrap.fill(closing, width=78)

    if include_excerpts:
        context_blocks = "\n\n".join(
            f"[Page {c['page']}]\n{c['text']}" for c in retrieved_chunks
        )
        handoff_prompt += f"\n\nExtracted text for reference:\n{context_blocks}"

    return {
        "found": True,
        "intent": intent,
        "message": f"Matched in {doc_name} ({page_list}) — Mode: {intent.upper()}.",
        "pages": pages,
        "prompt": handoff_prompt,
    }
