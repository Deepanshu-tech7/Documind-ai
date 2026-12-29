"""Benchmark DocuMind AI retrieval hit-rate and latency.

python eval.py                                     # built-in sample (smoke test)
python eval.py --pdf doc.pdf --testset qa.json     # your own benchmark
qa.json: [{"question": "...", "expected_page": 3}, ...]
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from app.rag_engine import RAGEngine

# One entry per page of the generated sample PDF: (page text, question answered on it)
SAMPLE = [
    ("Employees receive 24 days of paid annual leave each calendar year.",
     "How many vacation days do staff get?"),
    ("Remote work is allowed up to three days per week with manager approval.",
     "How often can I work from home?"),
    ("Travel expenses must be submitted within 30 days using form EXP-42.",
     "Which form is used to claim travel costs?"),
    ("Passwords must be at least 14 characters and rotated after any suspected breach.",
     "What is the minimum password length?"),
    ("The health insurance plan covers spouses and up to two children.",
     "Who else is covered by medical benefits?"),
    ("New hires complete a probation period of six months before confirmation.",
     "How long is the probation period?"),
    ("Each engineer has a learning budget of 1200 dollars per year for courses.",
     "How much money is available for training?"),
    ("Report security incidents to the on-call desk at extension 7788 immediately.",
     "Which extension handles security incidents?"),
    ("Parental leave is 26 weeks for primary caregivers at full salary.",
     "How long can a new parent take off?"),
    ("Company laptops are replaced every four years by the IT department.",
     "When do I get a new computer?"),
]


def build_pdf(page_texts: list[str]) -> bytes:
    """Write a minimal text PDF so the sample run needs no external files."""
    count = len(page_texts)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(page_texts):
        stream = f"BT /F1 11 Tf 40 750 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    pdf, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    pdf += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind AI benchmark")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--testset", type=Path)
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM call")
    parser.add_argument("--delay", type=float, default=2.0, help="pause between LLM calls (rate limits)")
    args = parser.parse_args()

    if bool(args.pdf) != bool(args.testset):
        parser.error("--pdf and --testset must be used together")
    engine = RAGEngine()
    if not args.retrieval_only and not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set. Add it to .env or use --retrieval-only.")

    if args.pdf:
        pdf_bytes = args.pdf.read_bytes()
        cases = json.loads(args.testset.read_text(encoding="utf-8"))
    else:
        pdf_bytes = build_pdf([text for text, _ in SAMPLE])
        cases = [{"question": q, "expected_page": p} for p, (_, q) in enumerate(SAMPLE, 1)]
    if not cases:
        sys.exit("The test set is empty.")

    pages, chunks = engine.ingest(pdf_bytes)
    # Warm up so model initialisation does not skew the first measurement.
    engine.retrieve("warm up", args.mode, args.top_k)

    hits, latencies = 0, []
    for number, case in enumerate(cases, start=1):
        start = time.perf_counter()
        sources = engine.retrieve(case["question"], args.mode, args.top_k)
        if not args.retrieval_only and sources:
            engine.generate(case["question"], sources)
        latencies.append(time.perf_counter() - start)

        hit = case["expected_page"] in {s.page for s in sources}
        hits += hit
        print(f"{number:>3}. {'HIT ' if hit else 'MISS'} {latencies[-1]:.3f}s  {case['question']}")
        if not args.retrieval_only and number < len(cases):
            time.sleep(args.delay)

    scope = "retrieval only" if args.retrieval_only else f"retrieval + {engine.model}"
    print(f"\nDocument: {pages} pages, {chunks} chunks | Questions: {len(cases)}")
    print(f"Mode: {args.mode} | top_k: {args.top_k} | Latency scope: {scope}")
    print(f"Retrieval Hit-Rate (%): {100 * hits / len(cases):.2f}")
    print(f"Average Latency (sec): {statistics.mean(latencies):.3f}")


if __name__ == "__main__":
    main()
