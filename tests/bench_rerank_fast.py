"""Offline A/B for the sequential cross-encoder. Requires room for two model contexts.

python3 tests/bench_rerank_fast.py --model MODEL.gguf --lib build/libcrispembed.so --corpus docs
Use --baseline to compare against an older build. Check backend selection on stderr.
"""
import argparse
import ctypes as c
import math
import os
from pathlib import Path
import random
from statistics import median
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from crispembed import CrispEmbed


def passages(root):
    rng = random.Random(31415)
    texts = []
    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        if len(text) > 1200:
            texts.append(text)
    if not texts:
        raise ValueError("Need Markdown files over 1200 characters")
    for _ in range(37):
        size = rng.randrange(680, 901)
        text = rng.choice(texts)
        start = rng.randrange(len(text) - size)
        yield text[start:start + size]


def batch(model, query, docs):
    fn = model._lib.crispembed_rerank_batch
    fn.argtypes = [c.c_void_p, c.c_char_p, c.POINTER(c.c_char_p), c.c_int, c.POINTER(c.c_float)]
    fn.restype = c.c_int
    values = (c.c_char_p * len(docs))(*(doc.encode() if doc is not None else None for doc in docs))
    scores = (c.c_float * len(docs))()
    if fn(model._ctx, query.encode(), values, len(docs), scores) != len(docs):
        raise RuntimeError("Incomplete batch")
    if not all(map(math.isfinite, scores)) or len(set(scores)) < 2:
        raise RuntimeError("Degenerate scores")
    return bytes(scores)


def raw_tokens(model, text):
    # Other raw encoder callers must still receive all rows, even on a reranker.
    fn = model._lib.crispembed_encode_tokens_raw
    fn.argtypes = [c.c_void_p, c.c_char_p, c.POINTER(c.c_int), c.POINTER(c.c_int)]
    fn.restype = c.POINTER(c.c_float)
    count, dim = c.c_int(), c.c_int()
    data = fn(model._ctx, text.encode(), c.byref(count), c.byref(dim))
    if not data or count.value < 2 or dim.value <= 0:
        raise RuntimeError("Missing token vectors")
    return count.value, dim.value, c.string_at(data, count.value * dim.value * c.sizeof(c.c_float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lib", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Need at least one round")
    docs = list(passages(args.corpus))
    query = "como a busca híbrida prioriza os fatos mais recentes sem perder as correções anteriores?"
    os.environ["CRISPEMBED_RERANK_BATCH_MASKED"] = "0"
    models = []
    for flag, path in enumerate((args.baseline or args.lib, args.lib)):
        os.environ["CRISPEMBED_RERANK_FAST"] = str(flag)
        models.append(CrispEmbed(args.model, lib_path=str(Path(path).resolve()), auto_download=False))

    edge = ["", None, query, "São Paulo… 日本語 😊", "a b c " * 800, query]
    for model in models:
        single = [model.rerank(query, d) if d is not None else 0.0 for d in edge]
        if batch(model, query, edge) != struct.pack(f"{len(edge)}f", *single):
            raise RuntimeError("Batch disagrees with single scores")
    if batch(models[0], query, edge) != batch(models[1], query, edge):
        raise RuntimeError("Edge case mismatch")
    if raw_tokens(models[0], docs[0]) != raw_tokens(models[1], docs[0]):
        raise RuntimeError("Token vector mismatch")

    times = [[], []]
    for i in range(args.rounds):
        results = []
        for arm in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = time.perf_counter()
            results.append(batch(models[arm], query, docs))
            times[arm].append(1000 * (time.perf_counter() - start))
        if results[0] != results[1]:
            raise RuntimeError(f"Float32 scores differ in round {i + 1}")
    before, after = map(median, times)
    print(f"{len(docs)} documents × {args.rounds} rounds, exact scores")
    print(f"Median batch latency {before:.1f} -> {after:.1f} ms ({before / after:.2f}x)")


if __name__ == "__main__":
    main()
