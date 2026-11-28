#!/usr/bin/env python3
"""把 data/spm_corpus_v1、v2、v3 用新 50k Unigram v2 词表编成 train/val memmap。

默认写到全新的 data/spm_v2_50k_unigram_{train,val}.bin，
以及 data/tokens_meta_spm_v2_50k_unigram.json。
绝对不会覆盖现用的 v1 / ext / ext2 bin、v1 词表或 checkpoints。
每种语言按「先 v1 后 v2 后 v3」的文档顺序抽取 10% 做验证集。
源文本是已清洗汇总的 v1+v2+v3 zh/en/ja，不用 data/spm_vocabs_v2/train_lines.txt。
路径均相对项目根目录，不写入本机绝对路径。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util
import numpy as np
from tokenizer import SPMTokenizer  # noqa: E402


def _load_encode_ext():
    path = ROOT / "scripts" / "encode_spm_corpus_ext.py"
    spec = importlib.util.spec_from_file_location("encode_spm_corpus_ext", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_EXT = _load_encode_ext()
SEED = _EXT.SEED
BinWriter = _EXT.BinWriter
rel = _EXT.rel
val_index_set = _EXT.val_index_set
encode_language_many = _EXT.encode_language_many
count_docs_many = _EXT.count_docs_many
resolve = _EXT.resolve

DEFAULT_CORPUS_DIRS = [
    Path("data") / "spm_corpus_v1",
    Path("data") / "spm_corpus_v2",
    Path("data") / "spm_corpus_v3",
]
DEFAULT_MODEL = Path("data") / "spm_vocabs_v2" / "spm_v2_50k_unigram.model"
DEFAULT_TRAIN_BIN = Path("data") / "spm_v2_50k_unigram_train.bin"
DEFAULT_VAL_BIN = Path("data") / "spm_v2_50k_unigram_val.bin"
DEFAULT_META = Path("data") / "tokens_meta_spm_v2_50k_unigram.json"
LANGS = ("zh", "en", "ja")

FORBIDDEN_BINS = {
    "data/spm_v1_50k_unigram_train.bin",
    "data/spm_v1_50k_unigram_val.bin",
    "data/spm_v1_50k_unigram_smoke_train.bin",
    "data/spm_v1_50k_unigram_smoke_val.bin",
    "data/spm_v1_50k_unigram_ext_train.bin",
    "data/spm_v1_50k_unigram_ext_val.bin",
    "data/spm_v1_50k_unigram_ext2_train.bin",
    "data/spm_v1_50k_unigram_ext2_val.bin",
    "data/spm_v1_50k_unigram_ext2_smoke_train.bin",
    "data/spm_v1_50k_unigram_ext2_smoke_val.bin",
    "data/seed_v2_zh_hq_v2_train.bin",
    "data/seed_v2_zh_hq_v2_val.bin",
}
FORBIDDEN_META = {
    "data/tokens_meta_spm_v1_50k_unigram.json",
    "data/tokens_meta_spm_v1_50k_unigram_ext.json",
    "data/tokens_meta_spm_v1_50k_unigram_ext2.json",
    "data/tokens_meta_spm_v1_50k_unigram_smoke.json",
    "data/tokens_meta_spm_v1_50k_unigram_ext2_smoke.json",
}
PROTECTED_PREFIXES = (
    "checkpoints/",
    "data/spm_vocabs_v1/",
    "data/spm_vocabs_v2/",
    "data/spm_corpus_v1/",
    "data/spm_corpus_v2/",
    "data/spm_corpus_v3/",
)


def assert_safe_bin(path: Path, *, kind: str) -> Path:
    path = resolve(path).resolve()
    try:
        rel_s = path.relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"拒绝：{kind} 不在项目内: {path.name}")
    if rel_s in FORBIDDEN_BINS:
        raise SystemExit(f"拒绝：{kind} 不能覆盖现用文件 {rel_s}")
    if any(rel_s.startswith(p) for p in PROTECTED_PREFIXES):
        raise SystemExit(f"拒绝：{kind} 命中保护路径 {rel_s}")
    return path


def assert_safe_meta(path: Path) -> Path:
    path = resolve(path).resolve()
    try:
        rel_s = path.relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"拒绝：meta 不在项目内: {path.name}")
    if rel_s in FORBIDDEN_META:
        raise SystemExit(f"拒绝：不能覆盖现用 meta {rel_s}")
    if any(rel_s.startswith(p) for p in PROTECTED_PREFIXES):
        raise SystemExit(f"拒绝：meta 命中保护路径 {rel_s}")
    return path


def main() -> int:
    p = argparse.ArgumentParser(
        description="Encode spm_corpus_v1 + v2 + v3 with v2 50k Unigram into new train/val bins"
    )
    p.add_argument(
        "--corpus-dir",
        action="append",
        type=Path,
        dest="corpus_dirs",
        help="可重复指定；默认 data/spm_corpus_v1、v2、v3",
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
        help="每种语言只编前 200 篇，写到 data/spm_v2_50k_unigram_smoke_*.bin",
    )
    args = p.parse_args()

    corpus_dirs = [resolve(d) for d in (args.corpus_dirs or DEFAULT_CORPUS_DIRS)]
    model_path = resolve(args.model)
    train_bin = assert_safe_bin(args.train_bin, kind="train-bin")
    val_bin = assert_safe_bin(args.val_bin, kind="val-bin")
    meta_path = assert_safe_meta(args.meta)

    max_docs = 200 if args.smoke else None
    if args.smoke:
        train_bin = assert_safe_bin(
            ROOT / "data" / "spm_v2_50k_unigram_smoke_train.bin", kind="train-bin"
        )
        val_bin = assert_safe_bin(
            ROOT / "data" / "spm_v2_50k_unigram_smoke_val.bin", kind="val-bin"
        )
        meta_path = assert_safe_meta(
            ROOT / "data" / "tokens_meta_spm_v2_50k_unigram_smoke.json"
        )

    sources = {lang: [d / f"{lang}.txt" for d in corpus_dirs] for lang in LANGS}
    missing = [rel(p) for paths in sources.values() for p in paths if not p.is_file()]
    if missing:
        print(f"[错误] 找不到语料: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not model_path.is_file():
        print(f"[错误] 找不到词表: {rel(model_path)}", file=sys.stderr)
        return 1
    # 正式编码绝不能误用词表训练抽样
    for path in [p for paths in sources.values() for p in paths]:
        if path.resolve() == (ROOT / "data" / "spm_vocabs_v2" / "train_lines.txt").resolve():
            print("[错误] 拒绝使用 data/spm_vocabs_v2/train_lines.txt 作为正式语料", file=sys.stderr)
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

    train_mix = {}
    if train_w.n > 0:
        for lang, info in per_lang.items():
            train_mix[lang] = round(100.0 * info["tokens_train"] / train_w.n, 2)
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
        "split": "per-language documents, v1 then v2 then v3",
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
        "train_token_share_pct": train_mix,
        "train_token_targets_pct": {"zh": 48, "en": 27, "ja": 25},
        "note": "用 v2 50k Unigram 编码 v1+v2+v3；未覆盖 data/spm_v1_50k_unigram_*.bin、ext 或 ext2。",
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    print(f"train: {rel(train_bin)}  {train_w.n:,} tokens  {train_bin.stat().st_size:,} bytes")
    print(f"val:   {rel(val_bin)}  {val_w.n:,} tokens  {val_bin.stat().st_size:,} bytes")
    print(f"meta:  {rel(meta_path)}")
    print(f"elapsed: {elapsed:.1f}s")
    for lang, info in per_lang.items():
        share = train_mix.get(lang)
        share_s = "" if share is None else f"  train_share={share:.2f}%"
        print(
            f"  {lang} train_tok={info['tokens_train']:,}  val_tok={info['tokens_val']:,}{share_s}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
