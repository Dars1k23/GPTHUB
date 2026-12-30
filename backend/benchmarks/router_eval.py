"""Compare four retrieval policies on one Section index, or replay saved results."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from statistics import mean

from .calibrate import ROOT, canonical, unique_paths, write_json
from .semantic_eval import load_inputs, diagnostic_row, summarize, paired, first_chunks
from gpthub.rag.retrieval.router import QueryRouter
from gpthub.rag.retrieval.fusion import document_id

MODES = ("dense", "bm25", "rrf", "router")


def summarize_group(details):
    routed = details["router"]
    counts = Counter(r["requested_mode"] for r in routed)
    metrics_by_mode = {m: summarize(rows) for m, rows in details.items()}
    for mode, rows in details.items():
        if all("literal_hit@10" in r for r in rows):
            metrics_by_mode[mode]["literal_hit@10"] = mean(r["literal_hit@10"] for r in rows)
    return {
        "metrics": metrics_by_mode,
        "route_counts": dict(counts),
        "fallbacks": sum(r["fallback"] for r in routed),
        "router_vs_dense": paired(details["dense"], routed),
        "details": details,
    }


def replay(path):
    """Reuse real saved rankings, no models, no claims about new latency."""
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    report = {"scope": "Offline replay of previously measured validation rankings. "
                       "No live model or latency measurement; exact group not available.",
              "source": str(path), "config": source.get("config"), "groups": {}}
    router = QueryRouter()
    for group, data in source["groups"].items():
        if group not in {"v4", "contrast"}:
            continue
        def get(name):
            rows = data["details"][name]
            if len({r["id"] for r in rows}) != len(rows):
                raise ValueError(f"duplicate query IDs in {name}")
            return {r["id"]: {k: v for k, v in r.items() if k != "ms"} for r in rows}
        dense, sparse, rrf = get("section_dense"), get("sparse_shared"), get("section_hybrid")
        if dense.keys() != sparse.keys() or dense.keys() != rrf.keys():
            raise ValueError("Inconsistent query IDs")
        details = {m: [] for m in MODES}
        for qid, d in dense.items():
            s, h = sparse[qid], rrf[qid]
            if any(r["query"] != d["query"] or r["gold"] != d["gold"] for r in (s, h)):
                raise ValueError(f"Inconsistent qrels: {qid}")
            result = router.retrieve(d["query"], dense=lambda: d["ranked"],
                                     bm25=lambda: s["ranked"])
            selected = s if result.selected == "bm25" else d
            details["dense"].append(d)
            details["bm25"].append(s)
            details["rrf"].append(h)
            details["router"].append({**selected, "requested_mode": result.requested,
                                      "selected_mode": result.selected, "reason": result.reason,
                                      "fallback": result.fallback})
        report["groups"][group] = summarize_group(details)
    if not report["groups"]:
        raise ValueError("No compatible validation data")
    return report


def inputs(groups):
    files, result = load_inputs(ROOT, [g for g in groups if g != "exact"])
    if "exact" in groups:
        rows = json.loads((ROOT / "router_exact_queries.json").read_text(encoding="utf-8"))
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Missing or duplicate exact queries")
        paths = {canonical(p.relative_to(ROOT / "corpus").as_posix()): p for p in files}
        for q in rows:
            if q["split"] != "validation" or not q["relevant"]:
                raise ValueError("Invalid exact query")
            if not all(canonical(p) in paths for p in q["relevant"]):
                raise ValueError("Missing gold")
            for e in q["evidence"]:
                t = paths[canonical(e["path"])].read_bytes().decode("utf-8-sig")
                if not 0 <= e["start"] < e["end"] <= len(t) or t[e["start"]:e["end"]] != e["text"]:
                    raise ValueError(f"Evidence changed: {q['id']}")
        result["exact"] = rows
    return files, result


def live(args):
    from gpthub.embeddings.model import EmbeddingModel
    from gpthub.embeddings.cache import CachedEmbeddingModel
    from gpthub.rag.ingestion.representation import ContextualEmbeddingModel, RepresentationConfig
    from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
    from gpthub.rag.storage.vocabulary import Vocabulary
    from gpthub.rag.retrieval.bm25 import BM25Encoder, BM25Config
    from gpthub.rag.storage.qdrant import VectorStore
    from gpthub.rag.context_builder import ContextBuilder, ContextConfig
    from gpthub.rag.engine import RAGEngine, RAGConfig

    files, groups = inputs(args.groups)
    base = EmbeddingModel()
    report = {"scope": "Live retrieval; fixed validation inputs; no reranker or LLM. "
                       "Exact group is a diagnostic known-item challenge, not a random workload.",
              "config": {"model": base.model_name, "representation": "section",
                         "prefix_tokens": 64, "heading_depth": 2, "chunk_size": 256,
                         "overlap": 32, "parent_size": 1024, "depth": 60,
                         "k1": 1.5, "b": .25, "avgdl": 150, "rrf_k": 10, "dense_weight": .5},
              "groups": {}}
    with ExitStack() as stack:
        cached = None if args.no_cache else stack.enter_context(
            CachedEmbeddingModel(base, args.cache, revision=args.cache_revision))
        emb = ContextualEmbeddingModel(cached if cached is not None else base,
                                       RepresentationConfig("section"))
        vocab = stack.enter_context(Vocabulary())
        store = stack.enter_context(VectorStore(emb.dimension))
        bm = BM25Encoder(LexicalTokenizer(), vocab, BM25Config(k1=1.5, b=.25, avgdl=150))
        builder = ContextBuilder(tokenizer=emb.model.tokenizer,
                                 config=ContextConfig(max_context_tokens=4096))
        engine = RAGEngine(emb, bm, store, None, builder, RAGConfig(
            chunk_size=256, overlap=32, parent_size=1024, candidate_k=60,
            retrieval_k=30, reranker_k=10, search_mode="router"))
        start = perf_counter()
        ids = {}
        for i, f in enumerate(files, 1):
            result = engine.index_file(f)
            path = canonical(f.relative_to(ROOT / "corpus").as_posix())
            did = str(result.document_id)
            if did in ids and ids[did] != path:
                raise ValueError(f"Duplicate document content: {path}")
            ids[did] = path
            if i % 50 == 0 or i == len(files):
                print(f"Indexed {i}/{len(files)} notes"
                      + (f" | cache {cached.cache_stats()}" if cached else ""), flush=True)
        report.update(documents=len(ids), chunks=store.count(),
                      index_seconds=perf_counter()-start,
                      cache=cached.cache_stats() if cached else None)
        print(f"Indexed {len(ids)} notes, {store.count()} chunks", flush=True)
        # Real live execution of each policy. Document cache does not cache queries.
        # Rotate policy order to reduce systematic warm-up advantages.
        for group, queries in groups.items():
            details = {m: [] for m in MODES}
            for i, q in enumerate(queries):
                order = MODES[i % len(MODES):] + MODES[:i % len(MODES)]
                for mode in order:
                    result = engine.retrieve(q["query"], mode=mode, top_k=60)
                    ranked = unique_paths(ids[document_id(p)] for p in result.points)
                    selected = first_chunks(result.points)
                    row = diagnostic_row(q, ranked, selected, ids,
                                         1000 * result.timings["total"])
                    row.update(requested_mode=result.requested_mode,
                               selected_mode=result.selected_mode,
                               reason=result.reason, fallback=result.fallback)
                    if group == "exact":
                        # Check literal occurrence in any selected passage; unlike
                        # offset evidence this accepts any occurrence in the file.
                        literal = q["evidence"][0]["text"]
                        row["literal_hit@10"] = any(
                            literal in p.payload["text"] for p in selected)
                    details[mode].append(row)
                if (i+1) % 25 == 0 or i+1 == len(queries):
                    print(f"{group}: {i+1}/{len(queries)}", flush=True)
            report["groups"][group] = summarize_group(details)
            write_json(args.output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Reuse semantic_v1.json offline")
    parser.add_argument("--groups", nargs="+", choices=["v4", "contrast", "exact"],
                        default=["v4", "contrast", "exact"])
    parser.add_argument("--cache", type=Path, default=Path("data/embedding_cache.sqlite3"))
    parser.add_argument("--cache-revision", help="Manual immutable revision if model snapshot cannot be identified")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("experiments/router_v1.json"))
    args = parser.parse_args()
    args.groups = list(dict.fromkeys(args.groups))
    report = replay(args.replay) if args.replay else live(args)
    write_json(args.output, report)
    for group, result in report["groups"].items():
        print(f"\n{group}: routes={result['route_counts']}; fallbacks={result['fallbacks']}")
        for mode, m in result["metrics"].items():
            print(f"{mode:8s} MRR@10={m['mrr@10']:.4f} Hit@1={m['hit@1']:.4f} "
                  f"Evidence@10={m.get('evidence_hit_80pct@10', 0):.4f}"
                  + (f" Literal@10={m['literal_hit@10']:.4f}" if "literal_hit@10" in m else ""))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
