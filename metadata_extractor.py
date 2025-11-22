import fitz
import json
import os
import re

PDF_PATH = "data/AeroMax_X9_Pro_Full_Technical_Manual.pdf"
OUTPUT_PATH = "processed/chunks.json"

# Regex for REAL chapter headings (the only thing we trust)
CHAPTER_PATTERN = re.compile(r"^(Chapter\s+\d+\s*:\s*.+)$", re.IGNORECASE)

def extract_chapter_from_text(text):
    """
    Looks for lines beginning with 'Chapter X:' in the page text.
    This is 100% reliable because your PDF has these headings explicitly.
    """
    for line in text.split("\n"):
        line = line.strip()
        if CHAPTER_PATTERN.match(line):
            return line
    return None

def chunk_text(text, max_words=120):
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

def process_pdf():
    doc = fitz.open(PDF_PATH)
    chunks = []
    current_chapter = "Unknown"

    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        text = page.get_text("text")

        # Look for chapter title in raw page text
        detected_chapter = extract_chapter_from_text(text)
        if detected_chapter:
            current_chapter = detected_chapter

        # Chunk the page text
        for chunk in chunk_text(text):
            if len(chunk.strip()) < 30:
                continue

            chunks.append({
                "page": page_index + 1,
                "chapter": current_chapter,
                "text": chunk
            })

    os.makedirs("processed", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Saved {len(chunks)} chunks to processed/chunks.json")

if __name__ == "__main__":
    process_pdf()
