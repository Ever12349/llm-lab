#!/usr/bin/env python3
"""把 data/spm_corpus_v1 的中英日正文编成 train/val memmap。

默认使用 50k Unigram。文档由空行分隔（与 prepare 脚本写入方式一致），
每个文档末尾插入 </s>；按语言各自抽取 10% 文档做验证集，再按语言顺序写入
（训练时随机窗口会跨语言采样）。
路径均相对项目根目录，不写入本机绝对路径。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import SPMTokenizer  # noqa: E402

DEFAULT_CORPUS_DIR = Path("data") / "spm_corpus_v1"
DEFAULT_MODEL = Path("data") / "spm_vocabs_v1" / "spm_v1_50k_unigram.model"
DEFAULT_TRAIN_BIN = Path("data") / "spm_v1_50k_unigram_train.bin"
DEFAULT_VAL_BIN = Path("data") / "spm_v1_50k_unigram_val.bin"
DEFAULT_META = Path("data") / "tokens_meta_spm_v1_50k_unigram.json"
LANGS = ("zh", "en", "ja")
SEED = 1337
FLUSH_EVERY = 2_000_000


def rel(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def iter_docs(path: Path):
    """按空行切分文档，与 prepare_spm_corpus_v1._iter_local_docs 一致。"""
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                if buf:
                    doc = "".join(buf).strip()
                    buf = []
                    if doc:
                        yield doc
            else:
                buf.append(line)
        if buf:
            doc = "".join(buf).strip()
            if doc:
                yield doc


def count_docs(path: Path) -> int:
    return sum(1 for _ in iter_docs(path))


def val_index_set(n_docs: int, train_ratio: float, seed: int) -> set[int]:
    if n_docs <= 1:
        return {0} if n_docs == 1 else set()
    n_val = max(1, int(n_docs * (1.0 - train_ratio)))
    n_val = min(n_val, n_docs - 1)
    rng = random.Random(seed)
    idx = list(range(n_docs))
    rng.shuffle(idx)
    return set(idx[:n_val])


class BinWriter:
    def __init__(self, path: Path, dtype: np.dtype):
        self.path = path
        self.tmp = path.with_suffix(path.suffix + ".tmp")
        if self.tmp.exists():
            self.tmp.unlink()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = dtype
        self.buf: list[np.ndarray] = []
        self.buf_n = 0
        self.n = 0
        self.max_id = 0

    def add(self, ids: list[int]) -> None:
        if not ids:
            return
        arr = np.asarray(ids, dtype=self.dtype)
        self.max_id = max(self.max_id, int(arr.max()))
        self.buf.append(arr)
        self.buf_n += len(arr)
        self.n += len(arr)
        if self.buf_n >= FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        arr = np.concatenate(self.buf)
        with self.tmp.open("ab") as f:
            arr.tofile(f)
        self.buf = []
        self.buf_n = 0

    def close(self) -> None:
        self.flush()
        if self.tmp.exists():
            self.tmp.replace(self.path)
        else:
            self.path.write_bytes(b"")


def encode_language(
    path: Path,
    tokenizer: SPMTokenizer,
    val_ids: set[int],
    train_w: BinWriter,
    val_w: BinWriter,
    *,
    eos_id: int,
    max_docs: int | None,
) -> dict:
    n_train_docs = 0
    n_val_docs = 0
    n_train_tok = 0
    n_val_tok = 0
    n_chars = 0
    n_bytes = 0
    skipped_empty = 0
    t0 = time.perf_counter()
    doc_i = -1
    for text in iter_docs(path):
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
                f"    {rel(path)}  docs={done:,}  "
                f"train_tok={n_train_tok:,}  val_tok={n_val_tok:,}  "
                f"{elapsed:.0f}s",
                flush=True,
            )
    return {
        "path": rel(path),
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
    p = argparse.ArgumentParser(description="Encode spm_corpus_v1 with a SentencePiece model")
    p.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--train-bin", type=Path, default=DEFAULT_TRAIN_BIN)
    p.add_argument("--val-bin", type=Path, default=DEFAULT_VAL_BIN)
    p.add_argument("--meta", type=Path, default=DEFAULT_META)
    p.add_argument("--train-ratio", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="每种语言只编前 200 篇，写到 data/spm_v1_50k_unigram_smoke_*.bin",
    )
    args = p.parse_args()

    corpus_dir = args.corpus_dir if args.corpus_dir.is_absolute() else ROOT / args.corpus_dir
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    train_bin = args.train_bin if args.train_bin.is_absolute() else ROOT / args.train_bin
    val_bin = args.val_bin if args.val_bin.is_absolute() else ROOT / args.val_bin
    meta_path = args.meta if args.meta.is_absolute() else ROOT / args.meta
    max_docs = 200 if args.smoke else None
    if args.smoke:
        train_bin = ROOT / "data" / "spm_v1_50k_unigram_smoke_train.bin"
        val_bin = ROOT / "data" / "spm_v1_50k_unigram_smoke_val.bin"
        meta_path = ROOT / "data" / "tokens_meta_spm_v1_50k_unigram_smoke.json"

    sources = {lang: corpus_dir / f"{lang}.txt" for lang in LANGS}
    missing = [rel(path) for path in sources.values() if not path.is_file()]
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

    lang_plan = {}
    for i, lang in enumerate(LANGS):
        path = sources[lang]
        print(f"统计 {lang} 文档数: {rel(path)}", flush=True)
        n_docs = count_docs(path)
        use_n = n_docs if max_docs is None else min(n_docs, max_docs)
        val_ids = val_index_set(use_n, args.train_ratio, args.seed + i)
        lang_plan[lang] = {"n_docs": n_docs, "use_n": use_n, "n_val": len(val_ids), "val_ids": val_ids}
        print(
            f"  {lang}: docs={n_docs:,}  encode={use_n:,}  "
            f"val_docs={len(val_ids):,}",
            flush=True,
        )

    train_w = BinWriter(train_bin, dtype)
    val_w = BinWriter(val_bin, dtype)
    t0 = time.perf_counter()
    per_lang = {}
    try:
        for lang in LANGS:
            print(f"编码 {lang} …", flush=True)
            info = encode_language(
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
        print(
            f"[错误] token id 超出 {dtype} 上限 {max_allowed}",
            file=sys.stderr,
        )
        return 1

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
        "split": "per-language documents",
        "doc_separator": "</s>",
        "smoke": bool(args.smoke),
        "corpus_dir": rel(corpus_dir),
        "corpus_files": [rel(sources[lang]) for lang in LANGS],
        "languages": per_lang,
        "n_train": train_w.n,
        "n_val": val_w.n,
        "n_tokens": train_w.n + val_w.n,
        "n_train_docs": sum(v["docs_train"] for v in per_lang.values()),
        "n_val_docs": sum(v["docs_val"] for v in per_lang.values()),
        "train_bin": rel(train_bin),
        "val_bin": rel(val_bin),
        "encode_seconds": round(elapsed, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train: {rel(train_bin)}  {train_w.n:,} tokens  {train_bin.stat().st_size:,} bytes")
    print(f"val:   {rel(val_bin)}  {val_w.n:,} tokens  {val_bin.stat().st_size:,} bytes")
    print(f"meta:  {rel(meta_path)}")
    print(f"elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
