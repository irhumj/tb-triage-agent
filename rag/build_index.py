"""
rag/build_index.py - turn the WHO TB guideline PDFs in rag/ into searchable passages.

Steps:
  1. Read every page of every PDF in rag/ (PyMuPDF) and note which WHO module it is.
  2. Label each passage with its section, using the PDF's own table of contents
     (a page can hold the end of one section and the start of the next).
  3. Drop pages that are not guidance (contents, acknowledgements, abbreviations, references).
  4. Remove the running header on each page (chapter title + printed page number).
  5. Split the text into passages of about 220 words, overlapping by about 40 words,
     so a sentence cut at a boundary still appears whole in one of the two passages.
  6. Save the passages to rag/chunks.json. search.py reads that file.

Run once from the project folder:   python rag/build_index.py
"""

import glob
import json
import os
import re

import pymupdf as fitz

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "chunks.json")
CHUNK_WORDS, OVERLAP_WORDS = 220, 40
SKIP_SECTIONS = ("contents", "acknowledgements", "abbreviations", "references")
MODULE_TITLES = {1: "Prevention", 2: "Screening", 3: "Diagnosis", 4: "Treatment", 5: "Children and adolescents",
                 6: "TB and comorbidities"}


def find_pdfs():
    pdfs = sorted(glob.glob(os.path.join(HERE, "*.pdf")))
    if not pdfs:
        raise FileNotFoundError("Put the WHO guideline PDFs in the rag/ folder first.")
    return pdfs


def module_of(path, doc):
    """Which WHO TB module is this PDF? Look in the file name, then on the first pages."""
    text = os.path.basename(path) + " " + " ".join(doc[i].get_text() for i in range(min(3, doc.page_count)))
    m = re.search(r"module\s*(\d)", text, flags=re.I)
    return int(m.group(1)) if m else None


def clean_page(text):
    """Drop the running header: 1-2 title lines followed by a printed page number (5, 25, ix...)."""
    lines = [l.strip() for l in text.splitlines()]
    for n in (1, 2):                                          # odd pages: 1 title line; even pages: 2
        if len(lines) > n and re.fullmatch(r"[0-9]+|[ivxlc]+", lines[n].lower()):
            lines = lines[n + 1:]
            break
    text = " ".join(l for l in lines if l)
    text = re.sub(r"-\s+(?=[a-z])", "", text)                # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def split_by_headings(text, headings):
    """Several sections can start on one page: cut the page text where each heading appears.

    Returns (heading_or_None, text) pieces; None = text that still belongs to the previous section.
    """
    pieces, low = [], text.lower()
    marks = sorted((low.find(norm(h)), h) for h in headings if low.find(norm(h)) >= 0)
    start, current = 0, None
    for pos, h in marks:
        if pos > start:
            pieces.append((current, text[start:pos]))
        start, current = pos, h
    pieces.append((current, text[start:]))
    return [(h, t.strip()) for h, t in pieces if t.strip()]


def chunk(words, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield " ".join(words[start:start + size])


def index_pdf(path, chunks):
    doc = fitz.open(path)
    module = module_of(path, doc)
    short = f"WHO Module {module}" if module else "WHO guideline"
    source = (f"WHO consolidated guidelines on tuberculosis. Module {module}: {MODULE_TITLES.get(module, '')}"
              if module else os.path.splitext(os.path.basename(path))[0])
    starts = {}
    for _, title, page in doc.get_toc():                      # [level, title, page]
        starts.setdefault(page, []).append(title.strip())

    before, section = len(chunks), ("Front matter" if starts else source)   # no contents list: use the title
    for page_no in range(1, doc.page_count + 1):
        text = clean_page(doc[page_no - 1].get_text())
        for heading, piece in split_by_headings(text, starts.get(page_no, [])):
            if heading:
                section = heading
            if section.lower().startswith(SKIP_SECTIONS) or "references" in section.lower():
                continue
            words = piece.split()
            if len(words) < 30:                               # headings alone or near-blank text
                continue
            for t in chunk(words):
                chunks.append({"id": len(chunks), "source": source, "source_short": short, "module": module,
                               "section": section, "pdf_page": page_no, "text": t})
    print(f"  {os.path.basename(path)}: {short}, {doc.page_count} pages -> {len(chunks) - before} passages")


def main():
    chunks = []
    for path in find_pdfs():
        index_pdf(path, chunks)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks}, f, ensure_ascii=False, indent=1)
    print(f"Saved {len(chunks)} passages to {OUT}")


if __name__ == "__main__":
    main()
