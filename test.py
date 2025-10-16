import streamlit as st
st.set_page_config(page_title="Multilingual Document Summarizer", layout="wide")

import fitz  # PyMuPDF
import os
import nltk
from nltk.tokenize import sent_tokenize
from transformers import pipeline
from concurrent.futures import ThreadPoolExecutor
import base64
import re

# Import Marathi backend
from marathi_backend import marathi_pdf_to_english_summary

nltk.download("punkt")

# -------------------------------
# Summarizer setup (English)
# -------------------------------
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# -------------------------------
# PDF Text Extractor (with cache)
# -------------------------------
def extract_text_from_pdf(pdf_path, cache_name):
    cache_path = cache_name + "_extracted.txt"

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text()

    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(text)

    return text

# -------------------------------
# Detect if text is Marathi
# -------------------------------
def is_marathi(text, threshold=0.15):
    """Detect Marathi by checking for Devanagari Unicode characters."""
    devanagari_chars = re.findall(r'[\u0900-\u097F]', text)
    ratio = len(devanagari_chars) / max(1, len(text))
    return ratio > threshold

# -------------------------------
# Sentence-aware trimming (~30%)
# -------------------------------
def enforce_ratio(summary, original_text, ratio=0.3):
    sentences = sent_tokenize(summary)
    target_len = int(len(original_text.split()) * ratio)

    final_summary = ""
    for sent in sentences:
        if len(final_summary.split()) + len(sent.split()) <= target_len:
            final_summary += " " + sent
        else:
            break
    return final_summary.strip()

# -------------------------------
# Smart sentence-based chunking
# -------------------------------
def split_into_chunks(text, max_chunk=1000):
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""

    for sent in sentences:
        if len(current_chunk) + len(sent) <= max_chunk:
            current_chunk += " " + sent
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sent
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# -------------------------------
# Summarization (English only)
# -------------------------------
def summarize_chunk(chunk, ratio=0.3):
    raw_summary = summarizer(
        chunk,
        max_length=120,
        min_length=80,
        do_sample=False
    )[0]["summary_text"]

    return enforce_ratio(raw_summary, chunk, ratio=ratio)

def summarize_text(text, cache_name, max_chunk=1000, ratio=0.3):
    cache_file = cache_name + "_summary.txt"

    # ✅ If summary already exists → reuse
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()

    chunks = split_into_chunks(text, max_chunk=max_chunk)

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(lambda c: summarize_chunk(c, ratio), chunks))

    summary = " ".join(results).strip()

    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(summary)

    return summary

# -------------------------------
# PDF Viewer Helper
# -------------------------------
def display_pdf(file):
    base64_pdf = base64.b64encode(file.read()).decode("utf-8")
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
    return pdf_display

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📄 Multilingual Document Summarizer")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    file_name = os.path.splitext(uploaded_file.name)[0]
    temp_pdf = uploaded_file.name

    with open(temp_pdf, "wb") as f:
        f.write(uploaded_file.getbuffer())

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📑 PDF Viewer")
        st.markdown(display_pdf(uploaded_file), unsafe_allow_html=True)

    # Extract text
    text = extract_text_from_pdf(temp_pdf, file_name)

    with col2:
        st.subheader("📝 Generated English Summary")

        if not text.strip():
            st.error("No text found in PDF.")
        else:
            with st.spinner("Analyzing and summarizing..."):
                try:
                    # Auto-detect Marathi
                    if is_marathi(text):
                        st.info("Detected Marathi content → translating and summarizing...")
                        result = marathi_pdf_to_english_summary(temp_pdf)
                        if "error" in result:
                            st.error("⚠️ " + result["error"])
                            summary = ""
                        else:
                            summary = result["summary"]
                    else:
                        # English text → normal summarization
                        summary = summarize_text(text, file_name, ratio=0.3)

                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
                    summary = ""

            if summary:
                st.success("✅ Summary generated successfully!")
                st.write(summary)
                st.download_button("Download Summary", summary, file_name=f"{file_name}_summary.txt")
