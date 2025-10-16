import fitz  # PyMuPDF
import os
import hashlib
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize
from concurrent.futures import ThreadPoolExecutor

nltk.download('punkt')

# -------------------------------
# Step 1: Extract text from PDF (with caching)
# -------------------------------
def extract_text_from_pdf(pdf_path):
    cache_path = pdf_path.replace(".pdf", ".txt")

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
# Helper: Trim summary by sentences (~30%)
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
# Step 2: Load summarizer globally
# -------------------------------
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# -------------------------------
# Step 5: Smart chunking (by sentence, not mid-characters)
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
# Step 3 + 6: Summarize text (parallel + cache)
# -------------------------------
def summarize_chunk(chunk, ratio=0.3):
    raw_summary = summarizer(
        chunk,
        max_length=120,
        min_length=80,
        do_sample=False
    )[0]['summary_text']

    return enforce_ratio(raw_summary, chunk, ratio=ratio)

def get_summary_cache_path(pdf_path, ratio):
    # unique cache filename based on file path + ratio
    file_hash = hashlib.md5((pdf_path + str(ratio)).encode()).hexdigest()
    return f"summary_{file_hash}.txt"

def summarize_text(text, pdf_path, max_chunk=1000, ratio=0.3):
    cache_file = get_summary_cache_path(pdf_path, ratio)

    # If cached summary exists, return it
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()

    # Otherwise, generate new summary
    chunks = split_into_chunks(text, max_chunk=max_chunk)

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(lambda c: summarize_chunk(c, ratio), chunks))

    summary = " ".join(results).strip()

    # Save to cache for future runs
    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(summary)

    return summary

# -------------------------------
# Step 7: Run the pipeline
# -------------------------------
pdf_path = "faltu.pdf"  # replace with your file
text = extract_text_from_pdf(pdf_path)
summary = summarize_text(text, pdf_path, ratio=0.3)

print("\n--- Summary ---\n")
print(summary)
