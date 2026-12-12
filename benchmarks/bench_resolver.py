"""Reproducible benchmark for CompanyResolver lookups.

What is measured (single Python process, in-process calls, no HTTP):

* cached lookups: ``CompanyResolver.resolve()`` for queries already in the
  TTL cache -- throughput and per-call p50/p95 latency;
* the fuzzy candidate stage of an uncached lookup:
  ``SimilarityScorer.batch_fuzzy_scores()`` against every indexed variant.

What is NOT measured: the sentence-BERT stage, uncached end-to-end latency,
model load time and memory. Those need the all-MiniLM-L6-v2 weights; run
with ``--with-model`` on a machine that can download them to add them.

Without ``--with-model`` the cache is warmed through ``resolve()`` with the
semantic stage replaced by a stub (semantic score = fuzzy score). A cache hit
returns before any scoring, so the stub does not affect the cached timings.

Usage::

    PYTHONPATH=. python benchmarks/bench_resolver.py --runs 5
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import time
from pathlib import Path

import numpy as np

from src.preprocessor import normalize_company_name
from src.resolver import CompanyResolver
from src.similarity import SimilarityScorer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample_companies.json"


class FuzzyOnlyScorer(SimilarityScorer):
    """Scorer whose semantic stage is a stub (no model download needed)."""

    def batch_semantic_scores(self, query, candidates):
        return self.batch_fuzzy_scores(query, candidates)


def queries_from_dataset() -> list[str]:
    with open(DATA, encoding="utf-8") as f:
        data = json.load(f)
    return [name for e in data for name in [e["canonical"], *e.get("variants", [])]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=50, help="passes over the query list per run")
    ap.add_argument("--with-model", action="store_true")
    args = ap.parse_args()

    queries = queries_from_dataset()
    print(f"python {platform.python_version()}, {len(queries)} queries "
          f"(every name in data/sample_companies.json), runs={args.runs}")

    if args.with_model:
        scorer = SimilarityScorer()
        t0 = time.perf_counter()
        scorer.load_model()
        print(f"model load (local cache): {time.perf_counter() - t0:.2f}s")
    else:
        scorer = FuzzyOnlyScorer()
    resolver = CompanyResolver(scorer=scorer)
    resolver.load_companies(DATA)
    variants = list(resolver._variant_index.keys())

    # Uncached pass (fills the cache)
    uncached_ms = []
    for q in queries:
        t0 = time.perf_counter()
        resolver.resolve(q)
        uncached_ms.append((time.perf_counter() - t0) * 1000)
    if args.with_model:
        print(f"uncached resolve (fuzzy + sentence-BERT): p50 {np.percentile(uncached_ms, 50):.2f} ms, "
              f"p95 {np.percentile(uncached_ms, 95):.2f} ms")

    # Cached throughput
    n_calls = len(queries) * args.repeat
    rates = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            for q in queries:
                resolver.resolve(q)
        rates.append(n_calls / (time.perf_counter() - t0))
    assert resolver.cache.stats()["hits"] >= n_calls * args.runs

    # Cached per-call latency
    lat_us = []
    for q in queries * 10:
        t0 = time.perf_counter()
        resolver.resolve(q)
        lat_us.append((time.perf_counter() - t0) * 1e6)

    print(f"cached resolve: median {statistics.median(rates):,.0f} lookups/s "
          f"(min {min(rates):,.0f}, max {max(rates):,.0f}; {n_calls:,} calls per run)")
    print(f"cached resolve latency: p50 {np.percentile(lat_us, 50):.1f} us, "
          f"p95 {np.percentile(lat_us, 95):.1f} us ({len(lat_us):,} calls)")

    # Fuzzy candidate stage (part of every uncached lookup)
    stage_ms = []
    for _ in range(args.runs):
        for q in queries:
            nq = normalize_company_name(q)
            t0 = time.perf_counter()
            scorer.batch_fuzzy_scores(nq, variants)
            stage_ms.append((time.perf_counter() - t0) * 1000)
    print(f"fuzzy stage vs {len(variants)} variants: p50 {np.percentile(stage_ms, 50):.3f} ms, "
          f"p95 {np.percentile(stage_ms, 95):.3f} ms per query")

    if args.with_model:
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"peak RSS: {rss_mb:.0f} MB")


if __name__ == "__main__":
    main()
