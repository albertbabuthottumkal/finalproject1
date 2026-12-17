#!/usr/bin/env python3
"""
Retrieval evaluation for MediGrounded: BM25 vs FAISS vs Hybrid (RRF).

WHAT IT DOES
  1. Builds an evaluation set (random chunks -> patient-style questions, or your own CSV).
  2. Runs the project's REAL dense, sparse and hybrid search functions on every query.
  3. Reports P@3, P@5, Hit@5, Recall@5, MRR@5 (all cut at rank 5) with 95% bootstrap CIs
     and per-query latency. Writes JSON, CSV and a Markdown table.

HOW TO USE
  - Edit ONLY get_adapters() below so it calls the project's existing code.
  - python eval_retrieval.py --selftest            (checks the script itself; fake data)
  - python eval_retrieval.py --mode llm --n 200    (questions written by an LLM from chunks)
  - python eval_retrieval.py --mode file --queries-file my_queries.csv   (hand-written; best)
  - python eval_retrieval.py --mode original --n 200  (uses stored question text: EASY, leaky)

RULES FOR HONEST RESULTS
  - Do not change retrieval code or parameters after seeing results.
  - Keep the seed fixed; report n, seed, mode and the overlap number printed at the end.
  - Relevance = chunks sharing the same 'group' as the source chunk (see get_adapters()).
"""
import argparse, csv, json, os, random, re, statistics, subprocess, sys, time
from datetime import datetime
from pathlib import Path

CUTOFF = 5          # every strategy is judged on its top-5 only
KS = (1, 3, 5)


# =====================================================================================
# EDIT THIS FUNCTION ONLY.  Return (chunks, dense_fn, sparse_fn, hybrid_fn).
#   chunks   : list of dicts {"id": str, "text": str, "group": str, "question": str|None}
#              - "id"    must be the SAME id that the search functions return
#              - "group" identifies chunks that answer the same question (e.g. same
#                source URL + question). If unknown, use group = id (single relevant chunk).
#              - "question" = stored question text if the chunk has one (else None)
#   dense_fn(query, k)  -> list of chunk ids, best first   (FAISS, as the app calls it)
#   sparse_fn(query, k) -> list of chunk ids, best first   (BM25, as the app calls it)
#   hybrid_fn(query, k) -> list of chunk ids, best first   (the app's RRF function;
#                          same top-5 per retriever, k=60, weights 0.5/0.5 as in the app)
# =====================================================================================
def get_adapters():
    from dotenv import load_dotenv
    load_dotenv()

    from embeddings.embedder import MedicalEmbedder
    from retrieval.faiss_retriever import FAISSRetriever
    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.hybrid_retriever import HybridRetriever
    from config.settings import TOP_K_DENSE, TOP_K_SPARSE, TOP_K_HYBRID, RRF_K, RRF_ALPHA

    # Initialize embedder and retrievers exactly as the app initializes them
    embedder = MedicalEmbedder()
    faiss_retriever = FAISSRetriever(embedder)
    if not faiss_retriever.load_index():
        raise RuntimeError("Failed to load FAISS index from disk.")

    bm25_retriever = BM25Retriever()
    if not bm25_retriever.load_index():
        raise RuntimeError("Failed to load BM25 index from disk.")

    hybrid_retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        bm25_retriever=bm25_retriever,
        rrf_k=RRF_K,
        rrf_alpha=RRF_ALPHA
    )

    # Build chunks list formatted for eval_retrieval.py
    chunks = []
    for c in faiss_retriever.chunks:
        # Extract question if present in MedQuAD Q:... \nA:... format
        q_match = re.search(r"^Q:\s*(.*?)\s*\nA:", c.text, re.MULTILINE)
        extracted_q = q_match.group(1).strip() if q_match else None

        chunks.append({
            "id": c.chunk_id,
            "text": c.text,
            "group": c.chunk_id,  # Each MedQuAD QA pair chunk is distinct (group = id)
            "question": extracted_q
        })

    def dense_fn(query: str, k: int):
        results = faiss_retriever.search(query, top_k=k)
        return [r.chunk.chunk_id for r in results]

    def sparse_fn(query: str, k: int):
        results = bm25_retriever.search(query, top_k=k)
        return [r.chunk.chunk_id for r in results]

    def hybrid_fn(query: str, k: int):
        # Calls the app's real RRF code path with exact app settings
        results, _ = hybrid_retriever.search(
            query=query,
            top_k_dense=TOP_K_DENSE,
            top_k_sparse=TOP_K_SPARSE,
            top_k_final=k
        )
        return [r.chunk.chunk_id for r in results]

    return chunks, dense_fn, sparse_fn, hybrid_fn


# ------------------------------------------------------------------ self-test adapters
def _selftest_adapters(seed=0):
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(600)]
    chunks = []
    for i in range(300):
        words = [rng.choice(vocab) for _ in range(60)]
        chunks.append({"id": f"c{i}", "text": " ".join(words), "group": f"g{i // 2}", "question": None})
    toks = {c["id"]: set(_tok(c["text"])) for c in chunks}

    def sparse(q, k):
        qt = set(_tok(q))
        return [c for c, _ in sorted(((cid, len(qt & t)) for cid, t in toks.items()), key=lambda x: -x[1])[:k]]

    def dense(q, k):
        qt = set(_tok(q)); r = random.Random(hash(q) % 10_000)
        return [c for c, _ in sorted(((cid, len(qt & t) + r.random() * 2) for cid, t in toks.items()), key=lambda x: -x[1])[:k]]

    def hybrid(q, k):
        scores = {}
        for lst in (dense(q, 5), sparse(q, 5)):
            for rank, cid in enumerate(lst, 1):
                scores[cid] = scores.get(cid, 0) + 0.5 / (60 + rank)
        return [c for c, _ in sorted(scores.items(), key=lambda x: -x[1])][:k]

    return chunks, dense, sparse, hybrid


# ------------------------------------------------------------------ helpers
def _tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def overlap(query, text):
    q = set(_tok(query))
    return len(q & set(_tok(text))) / max(1, len(q))


def llm_question(passage, model, retries=3):
    from google import genai  # pip install google-genai ; key via GEMINI_API_KEY / GOOGLE_API_KEY
    client = genai.Client()
    prompt = (
        "You are simulating a patient who has never read this text. Below is a passage from a "
        "medical reference. Write ONE question (max 25 words) that a layperson might ask and "
        "that this passage answers. Use everyday words. Do not copy any phrase of 3 or more "
        "words from the passage. Output only the question.\n\nPASSAGE:\n" + passage[:1500])
    for a in range(retries):
        try:
            return client.models.generate_content(model=model, contents=prompt).text.strip().strip('"')
        except Exception as e:
            print("  generation retry:", e, file=sys.stderr); time.sleep(2 * (a + 1))
    raise RuntimeError("question generation failed")


def build_queries(args, chunks, outdir):
    cache = outdir / "queries.jsonl"
    if cache.exists() and not args.rebuild:
        qs = [json.loads(l) for l in cache.read_text().splitlines() if l.strip()]
        print(f"Reusing {len(qs)} cached queries from {cache}"); return qs
    by_group = {}
    for c in chunks:
        by_group.setdefault(c["group"], set()).add(c["id"])
    if args.mode == "file":
        qs = []
        with open(args.queries_file, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                rel = {x.strip() for x in row["relevant_ids"].split("|") if x.strip()}
                qs.append({"qid": f"q{i}", "query": row["query"], "relevant": sorted(rel), "chunk_id": None,
                           "overlap": None})
    else:
        rng = random.Random(args.seed)
        pool = [c for c in chunks if len(c["text"]) >= args.min_chars]
        sample = rng.sample(pool, min(args.n, len(pool)))
        qs = []
        for i, c in enumerate(sample):
            if args.selftest:
                q = " ".join(rng.sample(_tok(c["text"]), 8))
            elif args.mode == "original":
                if not c.get("question"): continue
                q = c["question"]
            else:
                if not args.gen_model: sys.exit("Set --gen-model or EVAL_GEN_MODEL for --mode llm")
                q = llm_question(c["text"], args.gen_model)
            qs.append({"qid": f"q{i}", "query": q, "relevant": sorted(by_group.get(c["group"], {c["id"]})),
                       "chunk_id": c["id"], "overlap": round(overlap(q, c["text"]), 3)})
            if (i + 1) % 25 == 0: print(f"  built {i + 1}/{len(sample)} queries")
    cache.write_text("\n".join(json.dumps(q) for q in qs))
    return qs


def score(ranked, relevant):
    ranked = ranked[:CUTOFF]
    first = next((i + 1 for i, c in enumerate(ranked) if c in relevant), None)
    out = {"rr": 1.0 / first if first else 0.0}
    for k in KS:
        hits = sum(c in relevant for c in ranked[:k])
        out[f"p@{k}"] = hits / k
        out[f"hit@{k}"] = 1.0 if hits else 0.0
        out[f"r@{k}"] = hits / len(relevant)
    return out


def boot_ci(vals, B=2000, seed=0):
    r = random.Random(seed); n = len(vals)
    m = sorted(sum(vals[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["llm", "original", "file"], default="llm")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--queries-file")
    ap.add_argument("--gen-model", default=os.getenv("EVAL_GEN_MODEL"))
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--rebuild", action="store_true", help="ignore cached queries")
    ap.add_argument("--selftest", action="store_true", help="run on fake data to test this script")
    args = ap.parse_args()
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    chunks, dense, sparse, hybrid = _selftest_adapters() if args.selftest else get_adapters()
    ids = {c["id"] for c in chunks}
    print(f"{len(chunks)} chunks loaded")
    queries = build_queries(args, chunks, outdir)
    missing = [q for q in queries if not set(q["relevant"]) <= ids]
    if missing: sys.exit(f"{len(missing)} queries reference chunk ids not in the corpus (check id mapping)")

    methods = {"BM25 sparse": sparse, "FAISS dense": dense, "Hybrid RRF": hybrid}
    for fn in methods.values():                      # warm-up (model load, caches)
        for q in queries[:3]: fn(q["query"], CUTOFF)

    per = {m: {"lat": [], "rows": []} for m in methods}
    for i, q in enumerate(queries):
        rel = set(q["relevant"])
        for m, fn in methods.items():
            t = time.perf_counter(); ranked = fn(q["query"], CUTOFF); lat = (time.perf_counter() - t) * 1000
            per[m]["lat"].append(lat); per[m]["rows"].append(score([str(x) for x in ranked], rel))
        if (i + 1) % 50 == 0: print(f"  evaluated {i + 1}/{len(queries)}")

    metrics = ["p@3", "p@5", "hit@5", "r@5", "rr"]
    summary = {}
    for m in methods:
        s = {}
        for k in metrics:
            v = [r[k] for r in per[m]["rows"]]
            lo, hi = boot_ci(v)
            s[k] = {"mean": sum(v) / len(v), "ci95": [lo, hi]}
        s["latency_ms"] = {"mean": statistics.mean(per[m]["lat"]), "median": statistics.median(per[m]["lat"])}
        summary[m] = s
    # paired comparison on MRR
    def paired(a, b):
        d = [x["rr"] - y["rr"] for x, y in zip(per[a]["rows"], per[b]["rows"])]
        lo, hi = boot_ci(d); return {"mean_diff": sum(d) / len(d), "ci95": [lo, hi]}
    comparisons = {"Hybrid - FAISS (MRR@5)": paired("Hybrid RRF", "FAISS dense"),
                   "Hybrid - BM25 (MRR@5)": paired("Hybrid RRF", "BM25 sparse")}

    ovs = [q["overlap"] for q in queries if q.get("overlap") is not None]
    meta = {"date": datetime.now().isoformat(timespec="seconds"), "mode": "selftest" if args.selftest else args.mode,
            "n_queries": len(queries), "seed": args.seed, "corpus_chunks": len(chunks),
            "gen_model": args.gen_model if args.mode == "llm" else None, "cutoff": CUTOFF,
            "mean_query_chunk_word_overlap": round(statistics.mean(ovs), 3) if ovs else None,
            "avg_relevant_chunks_per_query": round(statistics.mean(len(q["relevant"]) for q in queries), 2),
            "git_commit": git_commit(), "python": sys.version.split()[0]}
    (outdir / "summary.json").write_text(json.dumps({"meta": meta, "results": summary, "comparisons": comparisons}, indent=2))
    with open(outdir / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["qid", "query", "n_relevant", "method"] + metrics)
        for i, q in enumerate(queries):
            for m in methods:
                r = per[m]["rows"][i]; w.writerow([q["qid"], q["query"], len(q["relevant"]), m] + [round(r[k], 4) for k in metrics])

    f3 = lambda x: f"{x:.3f}"
    lines = ["| Strategy | P@3 | P@5 | Hit@5 | Recall@5 | MRR@5 (95% CI) | Latency mean / median (ms) |", "|---|---|---|---|---|---|---|"]
    for m, s in summary.items():
        lines.append(f"| {m} | {f3(s['p@3']['mean'])} | {f3(s['p@5']['mean'])} | {f3(s['hit@5']['mean'])} | {f3(s['r@5']['mean'])} | "
                     f"{f3(s['rr']['mean'])} [{f3(s['rr']['ci95'][0])}, {f3(s['rr']['ci95'][1])}] | "
                     f"{s['latency_ms']['mean']:.1f} / {s['latency_ms']['median']:.1f} |")
    lines += ["", "Paired differences (mean, 95% CI):"] + [f"- {k}: {f3(v['mean_diff'])} [{f3(v['ci95'][0])}, {f3(v['ci95'][1])}]" for k, v in comparisons.items()]
    lines += ["", "Setup: " + json.dumps(meta)]
    (outdir / "summary.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))
    print(f"\nFiles written to {outdir}/")
    if meta["mean_query_chunk_word_overlap"] is not None and meta["mean_query_chunk_word_overlap"] > 0.6:
        print("WARNING: queries share most words with their chunks; results will be optimistic.")


if __name__ == "__main__":
    main()
