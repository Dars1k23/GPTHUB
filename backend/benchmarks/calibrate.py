"""Run from rag-engine root. Offline replay needs only the Python stdlib."""
import argparse
import os
import json
import statistics
import unicodedata
from pathlib import Path
from time import perf_counter

from gpthub.rag.retrieval.fusion import (
    document_id, rank_documents, rank_point_documents, select_chunks,
)

ROOT = Path(os.environ.get("GPTHUB_BENCHMARK_DIR", Path(__file__).resolve().parent / "data")).expanduser()


def canonical(path: str) -> str:
    # Normalize identifiers for comparisons, not actual filesystem paths.
    return unicodedata.normalize("NFC", path)


def unique_paths(paths):
    return list(dict.fromkeys(canonical(p) for p in paths))


def normalize_row(row):
    gold = unique_paths(row["gold"])
    if not gold:
        raise ValueError(f"No gold documents: {row['id']}")
    return {**row, "gold": gold, "ranked": unique_paths(row["ranked"])}


def metrics(rows):
    if not rows:
        raise ValueError("No queries to evaluate")
    rows = [normalize_row(r) for r in rows]
    ranks = [
        next((i for i, x in enumerate(r["ranked"], 1) if x in r["gold"]), None)
        for r in rows
    ]
    n = len(rows)
    out = {
        f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n
        for k in (1, 5, 10)
    }
    out["mrr@10"] = statistics.mean(
        1 / r if r is not None and r <= 10 else 0 for r in ranks
    )
    out["recall@10"] = statistics.mean(
        len(set(r["ranked"][:10]) & set(r["gold"])) / len(r["gold"])
        for r in rows
    )
    if all("ms" in r for r in rows):
        out["latency_p50_ms"] = statistics.median(r["ms"] for r in rows)
    out["queries"] = n
    out["rank_by_query"] = {r["id"]: rank for r, rank in zip(rows, ranks)}
    return out


def _grid_key(weight, k):
    return f"weighted_doc_rrf_w{weight:g}_k{k}"


def offline_replay(path, weights, rrf_ks):
    report = []
    for entry in json.loads(Path(path).read_text(encoding="utf-8")):
        if entry["split"] != "validation":
            raise ValueError("Offline parameter sweep is restricted to validation")
        details = entry["details"]
        corrected = {mode: metrics(rows) for mode, rows in details.items()}
        dense = {r["id"]: normalize_row(r) for r in details["dense"]}
        sparse = {r["id"]: normalize_row(r) for r in details["sparse"]}
        if len(dense) != len(details["dense"]) or len(sparse) != len(details["sparse"]):
            raise ValueError("Duplicate query IDs")
        if dense.keys() != sparse.keys():
            raise ValueError("Dense and sparse query IDs differ")
        trials = {}
        for w in weights:
            for k in rrf_ks:
                rows = []
                for qid, d in dense.items():
                    s = sparse[qid]
                    if set(d["gold"]) != set(s["gold"]):
                        raise ValueError(f"Inconsistent qrels: {qid}")
                    ordered = rank_documents(d["ranked"], s["ranked"],
                                             dense_weight=w, rrf_k=k)
                    rows.append({"id": qid, "gold": d["gold"],
                                 "ranked": [r.document_id for r in ordered]})
                # No fabricated latency for replayed fusion.
                trials[_grid_key(w, k)] = metrics(rows)
        report.append({"size": entry["size"], "split": entry["split"],
                       "original_metrics": entry["metrics"],
                       "corrected": corrected, "offline_fusion": trials})
    return {"scope": "Offline fusion of saved, truncated document rankings; "
                     "not a live Qdrant or reranker run.", "runs": report}


def _row(query, ranked, ms):
    return {"id": query["id"], "gold": query["relevant"],
            "ranked": unique_paths(ranked), "ms": ms}


def _ms(start):
    return (perf_counter() - start) * 1000


def live(args):
    # Optional heavyweight project imports are deliberately kept out of replay.
    from gpthub.embeddings.model import EmbeddingModel
    from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
    from gpthub.rag.storage.vocabulary import Vocabulary
    from gpthub.rag.retrieval.bm25 import BM25Encoder, BM25Config
    from gpthub.rag.storage.qdrant import VectorStore
    from gpthub.rag.retrieval.reranker import QwenReranker, RerankerConfig
    from gpthub.rag.context_builder import ContextBuilder, ContextConfig
    from gpthub.rag.engine import RAGEngine, RAGConfig

    queries = [q for q in json.loads((ROOT / "queries.json").read_text(encoding="utf-8"))
               if q["split"] == args.split]
    corpus = ROOT / "corpus"
    files = sorted(corpus.rglob("*.md"))
    if not queries or not files:
        raise ValueError("Missing selected queries or corpus")
    paths = [canonical(p.relative_to(corpus).as_posix()) for p in files]
    if len(set(paths)) != len(paths):
        raise ValueError("Corpus paths collide after Unicode normalization")
    missing = {canonical(p) for q in queries for p in q["relevant"]} - set(paths)
    if missing:
        raise ValueError(f"Gold files not present: {sorted(missing)}")

    emb, tok = EmbeddingModel(), LexicalTokenizer()
    reranker = QwenReranker(config=RerankerConfig()) if args.rerank else None
    report = {"scope": "Live retrieval, no LLM generation or context construction",
              "runs": []}
    for size in args.sizes:
        overlap = round(size * args.overlap)
        # New local stores per index configuration, like run.py v0.1.
        with Vocabulary() as vocab, VectorStore(emb.dimension) as store:
            bm = BM25Encoder(tok, vocab, BM25Config(k1=args.k1, b=args.b, avgdl=args.avgdl))
            builder = ContextBuilder(tokenizer=emb.model.tokenizer,
                                     config=ContextConfig(max_context_tokens=4096))
            engine = RAGEngine(emb, bm, store, reranker, builder, RAGConfig(
                chunk_size=size, overlap=overlap, parent_size=max(1024, size),
                candidate_k=max(50, max(args.depths)), retrieval_k=30, reranker_k=10))
            ids = {}
            started = perf_counter()
            for f, path in zip(files, paths):
                result = engine.index_file(f)
                doc_id = str(result.document_id)
                if doc_id in ids and ids[doc_id] != path:
                    raise ValueError(f"Duplicate document ID across corpus paths: {path}")
                ids[doc_id] = path
            index_seconds = perf_counter() - started
            print(f"Indexed size={size}: {len(ids)} documents, {store.count()} chunks "
                  f"in {index_seconds:.2f}s", flush=True)

            def path_rank(points):
                return unique_paths(ids[document_id(p)] for p in points)

            by_depth = {}
            for depth in args.depths:
                modes = {}
                def add(mode, row):
                    modes.setdefault(mode, []).append(row)
                for q in queries:
                    start = perf_counter()
                    dq = emb.embed_query(q["query"])
                    dense_encode = _ms(start)
                    start = perf_counter()
                    sq = bm.encode_query(q["query"])
                    sparse_encode = _ms(start)

                    start = perf_counter()
                    d = store.search_dense(dq, top_k=depth)
                    dense_retrieval = _ms(start)
                    start = perf_counter()
                    s = store.search_sparse(sq, top_k=depth)
                    sparse_retrieval = _ms(start)
                    add("dense", _row(q, path_rank(d), dense_encode + dense_retrieval))
                    add("sparse", _row(q, path_rank(s), sparse_encode + sparse_retrieval))

                    start = perf_counter()
                    h = store.search_hybrid(dq, sq, top_k=depth,
                                            candidate_k=max(50, depth))
                    add("native_hybrid", _row(q, path_rank(h),
                                               dense_encode + sparse_encode + _ms(start)))

                    base_ms = dense_encode + sparse_encode + dense_retrieval + sparse_retrieval
                    for w in args.weights:
                        for k in args.rrf_ks:
                            start = perf_counter()
                            ordered = rank_point_documents(d, s, dense_weight=w, rrf_k=k)
                            fusion_ms = _ms(start)
                            ranked = [ids[r.document_id] for r in ordered]
                            add(_grid_key(w, k), _row(q, ranked, base_ms + fusion_ms))

                    # Compare the same set of candidates before/after reranking.
                    # Run once per query only at the largest requested depth.
                    if reranker is not None and depth == max(args.depths):
                        start = perf_counter()
                        ordered = rank_point_documents(
                            d, s, dense_weight=args.rerank_weight, rrf_k=args.rerank_rrf_k)
                        candidates = select_chunks(
                            ordered, d, s, max_documents=args.rerank_documents,
                            chunks_per_document=args.chunks_per_document,
                            dense_weight=args.rerank_weight, rrf_k=args.rerank_rrf_k)
                        candidate_ms = base_ms + _ms(start)
                        add("rerank_candidates", _row(q, path_rank(candidates), candidate_ms))
                        start = perf_counter()
                        result = reranker.rerank(query=q["query"], candidates=candidates,
                                                 top_k=len(candidates)) if candidates else []
                        add("reranked_same_candidates", _row(
                            q, path_rank([r.point for r in result]), candidate_ms + _ms(start)))
                by_depth[str(depth)] = {"metrics": {m: metrics(r) for m, r in modes.items()},
                                        "details": modes}
                print(f"Finished size={size}, depth={depth}", flush=True)

            report["runs"].append({
                "size": size, "split": args.split, "overlap": overlap,
                "k1": args.k1, "b": args.b, "avgdl": args.avgdl,
                "index_seconds": index_seconds, "chunks": store.count(),
                "documents": len(ids), "by_depth": by_depth,
                "reranker": {"enabled": args.rerank, "documents": args.rerank_documents,
                             "chunks_per_document": args.chunks_per_document,
                             "dense_weight": args.rerank_weight, "rrf_k": args.rerank_rrf_k},
            })
        write_json(args.output, report)
    return report


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, help="Replay validation JSON without models")
    p.add_argument("--output", type=Path)
    p.add_argument("--sizes", nargs="+", type=int, default=[256])
    p.add_argument("--depths", nargs="+", type=int, default=[30, 60, 100])
    p.add_argument("--weights", nargs="+", type=float, default=[.5, .65, .75, .8])
    p.add_argument("--rrf-ks", nargs="+", type=int, default=[10, 20, 60])
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=.75)
    p.add_argument("--avgdl", type=float, default=150)
    p.add_argument("--overlap", type=float, default=.125)
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--rerank-weight", type=float, default=.65)
    p.add_argument("--rerank-rrf-k", type=int, default=10)
    p.add_argument("--rerank-documents", type=int, default=12)
    p.add_argument("--chunks-per-document", type=int, default=1)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if any(v < 1 for v in args.sizes + args.depths + args.rrf_ks):
        p.error("sizes, depths and RRF k must be positive")
    if any(not 0 <= w <= 1 for w in args.weights + [args.rerank_weight]):
        p.error("weights must be between 0 and 1")
    if not 0 <= args.overlap < 1 or any(round(s * args.overlap) >= s for s in args.sizes):
        p.error("invalid overlap")
    if args.rerank_documents < 1 or args.chunks_per_document < 1 or args.rerank_rrf_k < 1:
        p.error("reranker candidate counts and k must be positive")
    for name in ("sizes", "depths", "weights", "rrf_ks"):
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    if args.split == "test" and (
        args.replay or any(len(x) != 1 for x in
                           (args.sizes, args.depths, args.weights, args.rrf_ks))
    ):
        p.error("Freeze one configuration before using the held-out test split")
    if args.split == "test" and args.rerank and (
        args.rerank_weight != args.weights[0] or args.rerank_rrf_k != args.rrf_ks[0]
    ):
        p.error("For test, rerank the same frozen fusion configuration")
    if args.replay:
        args.output = args.output or ROOT / "replay_corrected.json"
        report = offline_replay(args.replay, args.weights, args.rrf_ks)
    else:
        args.output = args.output or ROOT / f"calibration_v2_{args.split}.json"
        report = live(args)
    write_json(args.output, report)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
