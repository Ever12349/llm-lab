#!/usr/bin/env python3
"""把 data/spm_corpus_v1 与 data/spm_corpus_v2 一起编成扩展 train/val memmap。

使用现有 50k Unigram 词表，不重训词表。
默认写到全新的 data/spm_v1_50k_unigram_ext_{train,val}.bin，
以及 data/tokens_meta_spm_v1_50k_unigram_ext.json。
绝对不会覆盖正在使用的 data/spm_v1_50k_unigram_{train,val}.bin。
每种语言按「先 v1 后 v2」的文档顺序抽取 10% 做验证集。
路径均相对项目根目录，不写入本机绝对路径。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util
import numpy as np
from tokenizer import SPMTokenizer  # noqa: E402


def _load_encode_v1():
    path = ROOT / "scripts" / "encode_spm_corpus_v1.py"
    spec = importlib.util.spec_from_file_location("encode_spm_corpus_v1", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_V1E = _load_encode_v1()
SEED = _V1E.SEED
BinWriter = _V1E.BinWriter
count_docs = _V1E.count_docs
iter_docs = _V1E.iter_docs
rel = _V1E.rel
val_index_set = _V1E.val_index_set

DEFAULT_CORPUS_DIRS = [
    Path("data") / "spm_corpus_v1",
    Path("data") / "spm_corpus_v2",
]
DEFAULT_MODEL = Path("data") / "spm_vocabs_v1" / "spm_v1_50k_unigram.model"
DEFAULT_TRAIN_BIN = Path("data") / "spm_v1_50k_unigram_ext_train.bin"
DEFAULT_VAL_BIN = Path("data") / "spm_v1_50k_unigram_ext_val.bin"
DEFAULT_META = Path("data") / "tokens_meta_spm_v1_50k_unigram_ext.json"
LANGS = ("zh", "en", "ja")

FORBIDDEN_BINS = {
    "data/spm_v1_50k_unigram_train.bin",
    "data/spm_v1_50k_unigram_val.bin",
    "data/spm_v1_50k_unigram_smoke_train.bin",
    "data/spm_v1_50k_unigram_smoke_val.bin",
    "data/seed_v2_zh_hq_v2_train.bin",
    "data/seed_v2_zh_hq_v2_val.bin",
}


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def assert_safe_bin(path: Path, *, kind: str) -> Path:
    path = resolve(path).resolve()
    try:
        rel_s = path.relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"拒绝：{kind} 不在项目内: {path.name}")
    if rel_s in FORBIDDEN_BINS:
        raise SystemExit(f"拒绝：{kind} 不能覆盖现用文件 {rel_s}")
    if rel_s.startswith("checkpoints/") or rel_s.startswith("data/spm_vocabs_v1/"):
        raise SystemExit(f"拒绝：{kind} 命中保护路径 {rel_s}")
    if rel_s.startswith("data/spm_corpus_v1/"):
        raise SystemExit(f"拒绝：{kind} 不能写入 v1 语料目录")
    return path


def iter_docs_many(paths: list[Path]):
    for path in paths:
        yield from iter_docs(path)


def count_docs_many(paths: list[Path]) -> int:
    return sum(count_docs(path) for path in paths)


def encode_language_many(
    paths: list[Path],
    tokenizer: SPMTokenizer,
    val_ids: set[int],
    train_w: BinWriter,
    val_w: BinWriter,
    *,
    eos_id: int,
    max_docs: int | None,
) -> dict:
    """与 v1 encode_language 相同，但按多个文件顺序连起来编号。"""
    n_train_docs = 0
    n_val_docs = 0
    n_train_tok = 0
    n_val_tok = 0
    n_chars = 0
    n_bytes = 0
    skipped_empty = 0
    t0 = time.perf_counter()
    doc_i = -1
    for text in iter_docs_many(paths):
        if not text.strip():
            skipped_empty += 1
            continue
        doc_i += 1
        if max_docs is not None and doc_i >= max_docs:
            break
        ids = tokenizer.encode(text)
        ids.append(eos_id)
        n_chars += len(text)
        n_bytes += len(text.encode("utf-8"))
        is_val = doc_i in val_ids
        if is_val:
            val_w.add(ids)
            n_val_docs += 1
            n_val_tok += len(ids)
        else:
            train_w.add(ids)
            n_train_docs += 1
            n_train_tok += len(ids)
        done = n_train_docs + n_val_docs
        if done % 20000 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"    docs={done:,}  train_tok={n_train_tok:,}  "
                f"val_tok={n_val_tok:,}  {elapsed:.0f}s",
                flush=True,
            )
    return {
        "paths": [rel(p) for p in paths],
        "docs_total": n_train_docs + n_val_docs,
        "docs_train": n_train_docs,
        "docs_val": n_val_docs,
        "tokens_train": n_train_tok,
        "tokens_val": n_val_tok,
        "chars": n_chars,
        "bytes": n_bytes,
        "skipped_empty": skipped_empty,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(
        description="Encode spm_corpus_v1 + v2 into new ext train/val bins"
    )
    p.add_argument(
        "--corpus-dir",
        action="append",
        type=Path,
        dest="corpus_dirs",
        help="可重复指定；默认 data/spm_corpus_v1 与 data/spm_corpus_v2",
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--train-bin", type=Path, default=DEFAULT_TRAIN_BIN)
    p.add_argument("--val-bin", type=Path, default=DEFAULT_VAL_BIN)
    p.add_argument("--meta", type=Path, default=DEFAULT_META)
    p.add_argument("--train-ratio", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="每种语言只编前 200 篇，写到 data/spm_v1_50k_unigram_ext_smoke_*.bin",
    )
    args = p.parse_args()

    corpus_dirs = [resolve(d) for d in (args.corpus_dirs or DEFAULT_CORPUS_DIRS)]
    model_path = resolve(args.model)
    train_bin = assert_safe_bin(args.train_bin, kind="train-bin")
    val_bin = assert_safe_bin(args.val_bin, kind="val-bin")
    meta_path = resolve(args.meta)
    if meta_path.as_posix().endswith("tokens_meta_spm_v1_50k_unigram.json") or (
        meta_path.resolve() == (ROOT / "data" / "tokens_meta_spm_v1_50k_unigram.json").resolve()
    ):
        raise SystemExit("拒绝：不能覆盖现用 tokens_meta_spm_v1_50k_unigram.json")

    max_docs = 200 if args.smoke else None
    if args.smoke:
        train_bin = assert_safe_bin(
            ROOT / "data" / "spm_v1_50k_unigram_ext_smoke_train.bin", kind="train-bin"
        )
        val_bin = assert_safe_bin(
            ROOT / "data" / "spm_v1_50k_unigram_ext_smoke_val.bin", kind="val-bin"
        )
        meta_path = ROOT / "data" / "tokens_meta_spm_v1_50k_unigram_ext_smoke.json"

    sources = {lang: [d / f"{lang}.txt" for d in corpus_dirs] for lang in LANGS}
    missing = [rel(p) for paths in sources.values() for p in paths if not p.is_file()]
    if missing:
        print(f"[错误] 找不到语料: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not model_path.is_file():
        print(f"[错误] 找不到词表: {rel(model_path)}", file=sys.stderr)
        return 1

    print(f"加载词表: {rel(model_path)}", flush=True)
    tokenizer = SPMTokenizer.load(model_path)
    eos_id = tokenizer.eos_id
    if eos_id < 0:
        print("[错误] 词表没有 eos_id", file=sys.stderr)
        return 1
    if tokenizer.vocab_size > 65535:
        dtype = np.dtype(np.uint32)
    else:
        dtype = np.dtype(np.uint16)
    print(
        f"vocab_size={tokenizer.vocab_size}  eos_id={eos_id}  "
        f"unk_id={tokenizer.unk_id}  dtype={dtype}  "
        f"train_ratio={args.train_ratio}  seed={args.seed}"
        + ("  SMOKE n=200/lang" if args.smoke else ""),
        flush=True,
    )
    print("corpus: " + ", ".join(rel(d) for d in corpus_dirs), flush=True)

    lang_plan = {}
    for i, lang in enumerate(LANGS):
        paths = sources[lang]
        print(f"统计 {lang} 文档数: " + ", ".join(rel(p) for p in paths), flush=True)
        n_docs = count_docs_many(paths)
        use_n = n_docs if max_docs is None else min(n_docs, max_docs)
        val_ids = val_index_set(use_n, args.train_ratio, args.seed + i)
        lang_plan[lang] = {
            "n_docs": n_docs,
            "use_n": use_n,
            "n_val": len(val_ids),
            "val_ids": val_ids,
        }
        print(
            f"  {lang}: docs={n_docs:,}  encode={use_n:,}  val_docs={len(val_ids):,}",
            flush=True,
        )

    train_w = BinWriter(train_bin, dtype)
    val_w = BinWriter(val_bin, dtype)
    t0 = time.perf_counter()
    per_lang = {}
    try:
        for lang in LANGS:
            print(f"编码 {lang} …", flush=True)
            info = encode_language_many(
                sources[lang],
                tokenizer,
                lang_plan[lang]["val_ids"],
                train_w,
                val_w,
                eos_id=eos_id,
                max_docs=max_docs,
            )
            info["docs_listed"] = lang_plan[lang]["n_docs"]
            per_lang[lang] = info
            print(
                f"  {lang} 完成: train {info['docs_train']:,} 篇 / {info['tokens_train']:,} tok, "
                f"val {info['docs_val']:,} 篇 / {info['tokens_val']:,} tok, "
                f"{info['seconds']}s",
                flush=True,
            )
    except Exception:
        train_w.flush()
        val_w.flush()
        raise
    train_w.close()
    val_w.close()
    elapsed = time.perf_counter() - t0

    max_allowed = int(np.iinfo(dtype).max)
    if max(train_w.max_id, val_w.max_id) > max_allowed:
        print(f"[错误] token id 超出 {dtype} 上限 {max_allowed}", file=sys.stderr)
        return 1

    import json

    meta = {
        "tokenizer": rel(model_path),
        "tokenizer_backend": "spm",
        "vocab_size": tokenizer.vocab_size,
        "eos_id": eos_id,
        "unk_id": tokenizer.unk_id,
        "bos_id": tokenizer.bos_id,
        "pad_id": tokenizer.pad_id,
        "dtype": str(dtype),
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "split": "per-language documents, v1 then v2",
        "doc_separator": "</s>",
        "smoke": bool(args.smoke),
        "corpus_dirs": [rel(d) for d in corpus_dirs],
        "corpus_files": [rel(p) for lang in LANGS for p in sources[lang]],
        "languages": per_lang,
        "n_train": train_w.n,
        "n_val": val_w.n,
        "n_tokens": train_w.n + val_w.n,
        "n_train_docs": sum(v["docs_train"] for v in per_lang.values()),
        "n_val_docs": sum(v["docs_val"] for v in per_lang.values()),
        "train_bin": rel(train_bin),
        "val_bin": rel(val_bin),
        "encode_seconds": round(elapsed, 1),
        "note": "扩展编码；未覆盖 data/spm_v1_50k_unigram_{train,val}.bin。",
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train: {rel(train_bin)}  {train_w.n:,} tokens  {train_bin.stat().st_size:,} bytes")
    print(f"val:   {rel(val_bin)}  {val_w.n:,} tokens  {val_bin.stat().st_size:,} bytes")
    print(f"meta:  {rel(meta_path)}")
    print(f"elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
