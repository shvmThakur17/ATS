"""Usage: python scripts/coverage_report.py path/to/resume.pdf

Runs the parsing pipeline on any PDF and shows the chunks, the section of every block, and which source lines are missing from the chunks."""
import re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root (this file lives in scripts/)
sys.path.insert(0, str(ROOT))
pdf = Path(sys.argv[1])

from app.parsing.pdf_objects import extract_pdf
from app.parsing.layout import analyze_layout
from app.parsing.reading_order import analyze_reading_order
from app.parsing.logical_blocks import analyze_logical_blocks
from app.parsing.sections import detect_sections, resolve_logical_text
from app.parsing.entities import extract_entities
from app.parsing.records import build_records
from app.parsing.normalization import normalize_records
from app.parsing.canonical import build_canonical_resume
from app.parsing.chunks import compile_chunks

doc = extract_pdf(pdf)
layout = analyze_layout(doc)
order = analyze_reading_order(layout)
logical = analyze_logical_blocks(doc, layout, order)
text = resolve_logical_text(logical, doc)
sections = detect_sections(logical, text)
entities = extract_entities(sections, logical, text)
records = build_records(entities)
norm = normalize_records(records)
resume = build_canonical_resume(norm, pdf.name, len(doc.pages),
                                sum(len(p.logical_blocks) for p in logical.pages), len(entities.entities))
chunks = compile_chunks(resume, include_contact=False)

def n(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())

corpus = n(" ".join(c.text for c in chunks))
print("=== CHUNKS ===")
for c in chunks:
    print(f"[{c.chunk_id}] {c.chunk_type.value} ({len(c.text)} chars)")
    print("   " + c.text.replace("\n", "\n   ")[:400])
print()
print("chunk counts:", dict(Counter(c.chunk_type.value for c in chunks)))

print("\n=== SECTION ASSIGNMENT (per logical block) ===")
by_id = {b.logical_block_id: b for b in sections.blocks}
tot_chars = lost_chars = 0
lost_by_section = defaultdict(list)
cov_by_section = defaultdict(lambda: [0, 0])
for page in logical.pages:
    for blk in page.logical_blocks:
        a = by_id[blk.logical_block_id]
        t = text[blk.logical_block_id]
        first = " ".join(t.split())[:70]
        print(f"{blk.logical_block_id:8} {a.section_type.value:15} {'H' if a.is_heading else ' '} | {first}")
        if a.is_heading:
            continue
        for line in t.splitlines():
            ln = n(line)
            if len(ln) < 4:
                continue
            tot_chars += len(ln)
            cov_by_section[a.section_type.value][1] += len(ln)
            if ln not in corpus:
                lost_chars += len(ln)
                lost_by_section[a.section_type.value].append(line.strip())
            else:
                cov_by_section[a.section_type.value][0] += len(ln)

print("\n=== COVERAGE (non-heading source lines found verbatim in chunk text) ===")
print(f"overall: {100*(tot_chars-lost_chars)/max(tot_chars,1):.1f}% of {tot_chars} chars")
for s, (ok, tot) in sorted(cov_by_section.items()):
    print(f"  {s:15} {100*ok/max(tot,1):5.1f}%  ({tot} chars)")

print("\n=== SOURCE LINES NOT IN ANY CHUNK ===")
for s, lines in lost_by_section.items():
    print(f"-- {s}: {len(lines)} lines")
    for l in lines[:60]:
        print("     x", l[:110])

print("\n=== ENTITY TYPES BY SECTION ===")
cnt = Counter((e.section_type.value, e.entity_type.value) for e in entities.entities)
for (s, k), v in sorted(cnt.items()):
    print(f"  {s:15} {k:20} {v}")
print("unassigned entities:", len(resume.validation.unresolved))
for u in resume.validation.unresolved[:40]:
    print("   ", getattr(u, "entity_type", "?"), "|", " ".join(str(getattr(u, "raw_value", u)).split())[:100])
print("\ncandidate:", {k: v for k, v in resume.candidate.model_dump().items() if k != "provenance"})
