"""Experiment D, measure E: 30 citations from R1 answers checked against the source PDFs (offline, no API).
Selection (fixed before looking at results): the cited chunks of answered R1 items, unique, in order of first citation
(item order, then citation number); per statute at least 2, the rest by share of all R1 citations:
EA 9, Sabah 5, Sarawak 4, IRA / A1754 / awards / Act 732 / MWO 2024 / TLB 1980 2 each; within a statute, evenly spaced.
Checks per citation:
 (a) label: the shown citation equals the chunk's stored citation, the chunk was in the answer's context, and its marker
     [n] appears in the answer text;
 (b) text: the chunk content is found in the raw PyMuPDF text of the source PDF (independent of the project's parser),
     compared on lowercase letters and digits only; else the share of its 8-word shingles found (>= 0.9 = "near");
 (c) page: the PDF page where the chunk's opening words occur carries source_page as a standalone printed number
     (registry page_numbers: pdf_index documents: PDF page index + 1 == source_page).
Text and page results that are not exact are read by hand and explained in the manual notes (citation_inspection.csv).
Run: docker compose run --rm -T -e PYTHONPATH=/app ml python data/eval/runs/2026-12-06_end_to_end/citation_inspection.py
"""
import csv
import json
import re
from pathlib import Path

import fitz
import yaml

HERE = Path("/app/data/eval/runs/2026-12-06_end_to_end")
ALLOC = {"EA1955": 9, "SBH67": 5, "SWK76": 4, "IRA1967": 2, "A1754": 2, "ICA2025": 2, "NWCC2011": 2, "MWO2024": 2, "TLB1980": 2}
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
words = lambda s: re.findall(r"[a-z0-9]+", s.lower())

cfg = yaml.safe_load(open("/app/config/config.yaml", encoding="utf-8"))


def registry():
    docs = {}
    def walk(x):
        if isinstance(x, dict):
            if "chunk_prefix" in x and "file" in x:
                docs[x["chunk_prefix"]] = x
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(cfg)
    return docs


def select(records, store):
    seen, order = set(), []
    for r in sorted(records, key=lambda r: r["order"]):
        a = r["answer"]
        if not a or a["status"] != "answered":
            continue
        for c in sorted(a["citations"], key=lambda c: c["number"]):
            if c["chunk_id"] not in seen:
                seen.add(c["chunk_id"])
                order.append((c["chunk_id"], r, c))
    picked = []
    for prefix, k in ALLOC.items():
        pool = [x for x in order if x[0].split("_")[0] == prefix]
        picked += [pool[round(i * len(pool) / k)] for i in range(k)]
    assert len(picked) == 30 and len({p[0] for p in picked}) == 30
    return picked


def pages_of(path):
    doc = fitz.open(path)
    return [p.get_text() for p in doc]


def main():
    store = {c["chunk_id"]: c for f in ("chunks", "award_chunks") for c in map(json.loads, open(f"/app/data/processed/{f}.jsonl", encoding="utf-8"))}
    records = [json.loads(l) for l in open(HERE / "records_run1.jsonl", encoding="utf-8")]
    reg, cache, rows = registry(), {}, []
    for cid, rec, cit in select(records, store):
        ch = store[cid]
        prefix = cid.split("_")[0]
        path = f"/app/data/raw/court case/{ch['source_file']}" if prefix == "ICA2025" else f"/app/data/raw/{reg[prefix]['file']}"
        if path not in cache:
            cache[path] = pages_of(path)
        pages = cache[path]
        # (a)
        marker = re.search(rf"\[(?:[\d,\s–-]*\D)?{cit['number']}(?:\D[\d,\s–-]*)?\]", rec["answer"]["answer"]) is not None
        a_ok = cit["citation"] == ch["citation"] and cid in rec["answer"]["context_chunk_ids"] and marker
        # (b)
        body, whole = norm(ch["content"]), norm("".join(pages))
        if body and body in whole:
            text = "exact"
        else:
            w, doc_w = words(ch["content"]), " ".join(words("\n".join(pages)))
            sh = [" ".join(w[i:i + 8]) for i in range(0, max(1, len(w) - 7))]
            share = sum(s in doc_w for s in sh) / len(sh)
            text = f"near ({share:.2f})" if share >= 0.9 else f"CHECK ({share:.2f})"
        # (c)
        head = norm(" ".join(words(ch["content"])[:12]))
        hits = [i for i, p in enumerate(pages) if head and head in norm(p)]
        if not hits:  # opening words split across a page break: use the first 6 words
            head6 = norm(" ".join(words(ch["content"])[:6]))
            hits = [i for i, p in enumerate(pages) if head6 in norm(p)]
        sp = ch.get("source_page")
        if reg.get(prefix, {}).get("page_numbers") == "pdf_index":
            pg = [i + 1 for i in hits]
            page = "ok" if sp in pg else f"CHECK (text on PDF pages {pg})"
        else:
            printed = {i: {int(l.strip()) for l in pages[i].splitlines() if l.strip().isdigit()} for i in hits}
            page = "ok" if any(sp in s for s in printed.values()) else f"CHECK (text on PDF index {hits}, printed numbers {[sorted(s) for s in printed.values()]})"
        rows.append({"chunk_id": cid, "citation_shown": cit["citation"], "item": rec["id"], "set": rec["set"], "source_file": Path(path).name,
                     "source_page": sp, "a_label": "ok" if a_ok else f"CHECK (label {cit['citation'] == ch['citation']}, in context {cid in rec['answer']['context_chunk_ids']}, marker {marker})",
                     "b_text": text, "c_page": page, "manual_note": ""})
    with open(HERE / "citation_inspection_auto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['chunk_id']:32} {r['item']:14} p{r['source_page']!s:4} a={r['a_label'][:40]:8} b={r['b_text']:12} c={r['c_page'][:80]}")


main()
