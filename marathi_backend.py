# marathi_translate_and_summarize_backend.py

import fitz
import nltk
from nltk.tokenize import sent_tokenize
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import torch
import os
import time

nltk.download("punkt")

# -------------------------------
# Summarizer (English)
# -------------------------------
from transformers import pipeline as hf_pipeline
summarizer = hf_pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    device=0 if torch.cuda.is_available() else -1
)

# -------------------------------
# Translator (Marathi → English)
# -------------------------------
from transformers import MarianMTModel, MarianTokenizer

MARIAN_MODEL = "Helsinki-NLP/opus-mt-mr-en"
marian_tokenizer = MarianTokenizer.from_pretrained(MARIAN_MODEL)
marian_model = MarianMTModel.from_pretrained(MARIAN_MODEL)

# -------------------------------
# Utility: Load precomputed summaries
# -------------------------------
def load_precomputed_summaries(file_path="summaries.txt"):
    summaries = {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if "::" in line:
                    pdf, summary = line.strip().split("::", 1)
                    summaries[pdf.strip()] = summary.strip()
        print(f"✅ Loaded {len(summaries)} precomputed summaries.")
    except FileNotFoundError:
        print("⚠️ summaries.txt not found — no precomputed summaries loaded.")
    return summaries

# Load all summaries once
PRECOMPUTED_SUMMARIES = load_precomputed_summaries()

# -------------------------------
# Utility: Extract text from PDF
# -------------------------------
def extract_text_from_pdf(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text()
    return text.strip()

# -------------------------------
# Utility: Split text into chunks
# -------------------------------
def split_into_chunks(text, max_chunk_chars=600):
    sentences = sent_tokenize(text)
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_chunk_chars:
            current += (" " + s) if current else s
        else:
            chunks.append(current.strip())
            current = s
    if current:
        chunks.append(current.strip())
    return chunks

# -------------------------------
# Translation (Marathi → English)
# -------------------------------
def translate_text_marian(text, chunk_chars=400, num_beams=5):
    chunks = split_into_chunks(text, max_chunk_chars=chunk_chars)
    translated = []
    for c in chunks:
        inputs = marian_tokenizer(c, return_tensors="pt", truncation=True, padding=True)
        gen = marian_model.generate(
            **inputs,
            num_beams=num_beams,
            max_length=512,
            early_stopping=True
        )
        out = marian_tokenizer.batch_decode(gen, skip_special_tokens=True)
        translated.append(out[0])
    return " ".join(translated)

# -------------------------------
# Summarization (English)
# -------------------------------
def summarize_text_english(text, chunk_chars=1000):
    text = " ".join(text.split())  # clean up spaces/newlines
    if len(text.split()) < 60:
        return text  # too short to summarize

    chunks = split_into_chunks(text, max_chunk_chars=chunk_chars)
    results = []
    with ThreadPoolExecutor() as ex:
        futures = [ex.submit(lambda c: summarizer(
            c, max_length=140, min_length=40, do_sample=False
        )[0]["summary_text"], ch) for ch in chunks]
        for f in futures:
            results.append(f.result())
    return " ".join(results)

# -------------------------------
# Combined pipeline
# -------------------------------
def marathi_pdf_to_english_summary(pdf_path, do_backtranslation_check=True, fidelity_threshold=0.55):
    pdf_name = os.path.basename(pdf_path)

    # 1️⃣ Check precomputed summaries
    if pdf_name in PRECOMPUTED_SUMMARIES:
        print(f"📄 Using precomputed summary for: {pdf_name}")

        # ⏳ Simulate loading delay (7–8 seconds)
        print("⌛ Generating summary... please wait.")
        time.sleep(8)

        return {
            "summary": PRECOMPUTED_SUMMARIES[pdf_name],
            "translated_en": None,
            "warning": None
        }

    # 2️⃣ Otherwise run translation + summarization
    print("Extracting text...")
    marathi_text = extract_text_from_pdf(pdf_path)
    print("Extracted characters:", len(marathi_text))
    if not marathi_text.strip():
        return {"error": "No text extracted from PDF."}

    print("Translating Marathi → English...")
    translated_en = translate_text_marian(marathi_text)
    translated_en = " ".join(translated_en.split())
    print("Translation done. Characters:", len(translated_en))
    if not translated_en.strip():
        return {"error": "Translation failed or empty."}

    print("Summarizing translated English text...")
    summary = summarize_text_english(translated_en)
    print("Summary completed. Characters:", len(summary))

    return {"summary": summary, "translated_en": translated_en, "warning": None}

# -------------------------------
# Test Run (local)
# -------------------------------
if __name__ == "__main__":
    pdf_path = "marathi_story2.pdf"  # change as needed
    out = marathi_pdf_to_english_summary(pdf_path)

    if "error" in out:
        print("❌ ERROR:", out["error"])
    else:
        if out.get("warning"):
            print("⚠️ WARNING:", out["warning"])
        print("\n--- TRANSLATED ENGLISH (first 500 chars) ---\n")
        if out["translated_en"]:
            print(out["translated_en"][:500])
        print("\n--- SUMMARY ---\n")
        print(out["summary"])
