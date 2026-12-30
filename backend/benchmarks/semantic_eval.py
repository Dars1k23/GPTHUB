"""Paired contextual-embedding evaluation on the existing Obsidian corpus."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from .calibrate import ROOT, canonical, unique_paths, metrics, write_json
from gpthub.rag.ingestion.representation import ContextualEmbeddingModel, RepresentationConfig
from gpthub.rag.retrieval.fusion import document_id, rank_point_documents, select_chunks


class ParallelIndex:
    """Benchmark only: same chunks and sparse vectors, independent dense indexes."""

    def __init__(self, models, stores):
        self.models = models
        self.stores = stores
        self.primary = next(iter(models))
        self.dimension = models[self.primary].dimension
        self.extra_embedding_seconds = dict.fromkeys(models, 0.0)

    def add_chunks(self, chunks, dense_vectors, sparse_vectors):
        for mode, store in self.stores.items():
            vectors = dense_vectors
            if mode != self.primary:
                start = perf_counter()
                vectors = self.models[mode].embed_chunks(chunks)
                self.extra_embedding_seconds[mode] += perf_counter() - start
            store.add_chunks(chunks=chunks, dense_vectors=vectors,
                             sparse_vectors=sparse_vectors)

    def delete_document(self, document_id):
        for store in self.stores.values():
            store.delete_document(document_id)

    def count(self):
        counts = {s.count() for s in self.stores.values()}
        if len(counts) != 1:
            raise RuntimeError("Representation indexes contain different chunk counts")
        return counts.pop()


def _rank(ranked, relevant):
    return next((i for i, p in enumerate(ranked, 1) if p in relevant), None)


def evidence_coverage(evidence, points, ids):
    """Fraction of annotated source characters in the selected original chunks."""
    if not evidence:
        return None
    covered = total = 0
    for e in evidence:
        start, end = e["start"], e["end"]
        total += end - start
        spans = []
        for point in points:
            if ids[document_id(point)] != canonical(e["path"]):
                continue
            meta = point.payload["metadata"]
            a, b = max(start, meta["start"]), min(end, meta["end"])
            if a < b:
                spans.append((a, b))
        cursor = start
        for a, b in sorted(spans):
            covered += max(0, b - max(a, cursor))
            cursor = max(cursor, b)
    return covered / total if total else None


def first_chunks(points, limit=10):
    distinct = {}
    for p in points:
        distinct.setdefault(document_id(p), p)
    return list(distinct.values())[:limit]


def diagnostic_row(q, ranked, points, ids, ms):
    ranked = unique_paths(ranked)
    gold = unique_paths(q["relevant"])
    contrast = unique_paths(q.get("contrast", []))
    row = {
        "id": q["id"], "query": q["query"], "gold": gold,
        "contrast": contrast, "ranked": ranked, "ms": ms,
        "gold_rank": _rank(ranked, gold),
        "contrast_rank": _rank(ranked, contrast),
        "evidence_coverage@10": evidence_coverage(q.get("evidence", []), points, ids),
        "top_chunks": [
            {"path": ids[document_id(p)], "score": float(p.score),
             "start": p.payload["metadata"]["start"],
             "end": p.payload["metadata"]["end"],
             "text": p.payload["text"][:400]}
            for p in points[:3]
        ],
    }
    if contrast:
        g, c = row["gold_rank"], row["contrast_rank"]
        # At cutoff: both absent is a miss, not a successful preference.
        g = g if g is not None and g <= 10 else 11
        c = c if c is not None and c <= 10 else 11
        row["contrast_outcome@10"] = "target" if g < c else "confusable" if c < g else "both_missing"
    return row


def summarize(rows):
    out = metrics(rows)
    annotated = [r["evidence_coverage@10"] for r in rows
                 if r["evidence_coverage@10"] is not None]
    if annotated:
        out["mean_evidence_coverage@10"] = mean(annotated)
        out["evidence_hit_80pct@10"] = mean(x >= .8 for x in annotated)
    outcomes = [r["contrast_outcome@10"] for r in rows if "contrast_outcome@10" in r]
    if outcomes:
        out["contrast_counts@10"] = {name: outcomes.count(name)
                                       for name in ("target", "confusable", "both_missing")}
        out["contrast_preference@10"] = outcomes.count("target") / len(outcomes)
    return out


def paired(raw, contextual):
    baseline = {r["id"]: r for r in raw}
    current = {r["id"]: r for r in contextual}
    if baseline.keys() != current.keys():
        raise ValueError("Different query IDs in paired results")
    improved, worsened, unchanged = [], [], []
    for qid, previous in baseline.items():
        new = current[qid]
        a = min(previous["gold_rank"] or 11, 11)
        b = min(new["gold_rank"] or 11, 11)
        (improved if b < a else worsened if b > a else unchanged).append(qid)
    return {"improved": improved, "worsened": worsened, "unchanged": len(unchanged)}


def load_inputs(root, groups):
    corpus = root / "corpus"
    files = sorted(corpus.rglob("*.md"))
    by_path = {canonical(f.relative_to(corpus).as_posix()): f for f in files}
    if not files or len(files) != len(by_path):
        raise ValueError("Missing corpus or colliding paths")
    sources = {"v4": "queries.json", "contrast": "contrastive_queries.json"}
    query_groups = {}
    for group in groups:
        rows = [q for q in json.loads((root / sources[group]).read_text(encoding="utf-8"))
                if q["split"] == "validation"]
        if not rows or len({q["id"] for q in rows}) != len(rows):
            raise ValueError(f"Missing queries or duplicate query ID: {group}")
        for q in rows:
            for path in q["relevant"] + q.get("contrast", []):
                if canonical(path) not in by_path:
                    raise ValueError(f"Missing document: {path}")
            for e in q.get("evidence", []):
                source = by_path[canonical(e["path"])].read_bytes().decode("utf-8-sig")
                if not 0 <= e["start"] < e["end"] <= len(source):
                    raise ValueError(f"Invalid evidence offsets: {q['id']}")
                if source[e["start"]:e["end"]] != e["text"]:
                    raise ValueError(f"Evidence changed: {q['id']}")
        query_groups[group] = rows
    return files, query_groups


def live(args):
    from gpthub.embeddings.model import EmbeddingModel
    from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
    from gpthub.rag.storage.vocabulary import Vocabulary
    from gpthub.rag.retrieval.bm25 import BM25Encoder, BM25Config
    from gpthub.rag.storage.qdrant import VectorStore
    from gpthub.rag.context_builder import ContextBuilder, ContextConfig
    from gpthub.rag.engine import RAGEngine, RAGConfig

    files, groups = load_inputs(ROOT, args.groups)
    emb = EmbeddingModel()
    models = {m: ContextualEmbeddingModel(emb, RepresentationConfig(mode=m))
              for m in args.modes}
    corpus = ROOT / "corpus"
    ids = {}
    report = {
        "scope": "Live paired retrieval, only dense input changed. Validation only; no reranking.",
        "config": {"model": emb.model_name, "chunk_size": 256, "overlap": 32,
                   "parent_size": 1024, "depth": args.depth, "k1": 1.5, "b": .25,
                   "avgdl": 150, "dense_weight": .5, "rrf_k": 10,
                   "modes": args.modes, "prefix_tokens": 64, "heading_depth": 2},
        "groups": {},
    }
    with ExitStack() as stack:
        vocab = stack.enter_context(Vocabulary())
        stores = {m: stack.enter_context(VectorStore(emb.dimension)) for m in models}
        index = ParallelIndex(models, stores)
        bm = BM25Encoder(LexicalTokenizer(), vocab, BM25Config(k1=1.5, b=.25, avgdl=150))
        builder = ContextBuilder(tokenizer=emb.model.tokenizer,
                                 config=ContextConfig(max_context_tokens=4096))
        engine = RAGEngine(models[index.primary], bm, index, None, builder, RAGConfig(
            chunk_size=256, overlap=32, parent_size=1024, candidate_k=max(50, args.depth),
            retrieval_k=30, reranker_k=10))
        start = perf_counter()
        primary_embedding = 0.0
        for i, f in enumerate(files, 1):
            result = engine.index_file(f)
            path = canonical(f.relative_to(corpus).as_posix())
            did = str(result.document_id)
            if did in ids and ids[did] != path:
                raise ValueError(f"Duplicate document content across paths: {path}")
            ids[did] = path
            primary_embedding += result.timings.get("dense_encoding", 0.0)
            if i % 50 == 0:
                print(f"Indexed {i}/{len(files)} notes", flush=True)
        index.extra_embedding_seconds[index.primary] = primary_embedding
        report.update(documents=len(ids), chunks_per_mode=index.count(),
                      index_seconds_all_modes=perf_counter() - start,
                      embedding_seconds_by_mode=index.extra_embedding_seconds)
        print(f"Indexed {len(ids)} notes, {index.count()} chunks per mode", flush=True)

        def rank(points):
            return unique_paths(ids[document_id(p)] for p in points)

        for group, queries in groups.items():
            details = {}
            def add(name, q, ranked, points, ms):
                details.setdefault(name, []).append(diagnostic_row(q, ranked, points, ids, ms))
            for i, q in enumerate(queries, 1):
                start = perf_counter()
                dq = emb.embed_query(q["query"])
                d_encode = (perf_counter() - start) * 1000
                start = perf_counter()
                sq = bm.encode_query(q["query"])
                s_encode = (perf_counter() - start) * 1000
                start = perf_counter()
                s = stores[index.primary].search_sparse(sq, top_k=args.depth)
                s_time = (perf_counter() - start) * 1000
                add("sparse_shared", q, rank(s), first_chunks(s), s_encode + s_time)
                for mode, store in stores.items():
                    start = perf_counter()
                    d = store.search_dense(dq, top_k=args.depth)
                    d_time = (perf_counter() - start) * 1000
                    add(f"{mode}_dense", q, rank(d), first_chunks(d), d_encode + d_time)
                    start = perf_counter()
                    ordered = rank_point_documents(d, s, dense_weight=.5, rrf_k=10)
                    ranked = [ids[r.document_id] for r in ordered]
                    points = select_chunks(ordered, d, s, max_documents=10,
                                           chunks_per_document=1, dense_weight=.5, rrf_k=10)
                    add(f"{mode}_hybrid", q, ranked, points,
                        d_encode + d_time + s_encode + s_time + (perf_counter()-start)*1000)
                    if args.native_hybrid:
                        start = perf_counter()
                        h = store.search_hybrid(dq, sq, top_k=args.depth,
                                                candidate_k=max(50, args.depth))
                        add(f"{mode}_native", q, rank(h), first_chunks(h),
                            d_encode + s_encode + (perf_counter()-start)*1000)
                if i % 25 == 0 or i == len(queries):
                    print(f"{group}: {i}/{len(queries)} queries", flush=True)
            comparisons = {}
            if "raw" in models:
                for mode in models:
                    if mode == "raw":
                        continue
                    for branch in ("dense", "hybrid", "native") if args.native_hybrid else ("dense", "hybrid"):
                        comparisons[f"{mode}_{branch}_vs_raw"] = paired(
                            details[f"raw_{branch}"], details[f"{mode}_{branch}"])
            report["groups"][group] = {
                "metrics": {name: summarize(rows) for name, rows in details.items()},
                "paired": comparisons, "details": details,
            }
            write_json(args.output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=["raw", "title", "section"],
                        default=["raw", "section"])
    parser.add_argument("--groups", nargs="+", choices=["v4", "contrast"],
                        default=["v4", "contrast"])
    parser.add_argument("--depth", type=int, default=60)
    parser.add_argument("--native-hybrid", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("semantic_v1.json"))
    args = parser.parse_args()
    if args.depth < 10:
        parser.error("--depth must be at least 10")
    args.modes = list(dict.fromkeys(args.modes))
    args.groups = list(dict.fromkeys(args.groups))
    report = live(args)
    for group, data in report["groups"].items():
        print(f"\n{group}")
        for name, m in data["metrics"].items():
            print(f"{name:20s} MRR@10={m['mrr@10']:.4f} Hit@1={m['hit@1']:.4f} "
                  f"Evidence@10={m.get('evidence_hit_80pct@10', 0):.4f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
