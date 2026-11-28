#!/usr/bin/env python3
"""用 SentencePiece 在 v1+v2+v3 语料上训练 50k Unigram 词表（供下次 300M 使用）。

超参对齐 scripts/train_spm_vocabs_v1.py：character_coverage=0.9995、byte_fallback、
split_digits、train_extremely_large_corpus、max_sentence_length=8192、num_sub_iterations=2，
以及 <unk>=0 <s>=1 </s>=2 <pad>=3。

与 v1 的必要差异：
- 语料改为 data/spm_corpus_v{1,2,3} 的 zh/en/ja.txt
- 训练行按 zh48 / en27 / ja25 抽样（尽量用满数据：英文全用，中文约 98%，日文约 81%）
- 默认 input_sentence_size=8000000。v1 语料约 3.2GB / 1700 万行，可用 0（全量进内存）；
  本批平衡后约 15.5GB，全量加载会与 mid120 争抢 32GB 统一内存，故改为随机抽取 800 万行。
- 只训 50k Unigram；输出到 data/spm_vocabs_v2/，绝不写入 data/spm_vocabs_v1/

只训词表，不训练语言模型，不编码正式 bin。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIRS = (
    ROOT / "data" / "spm_corpus_v1",
    ROOT / "data" / "spm_corpus_v2",
    ROOT / "data" / "spm_corpus_v3",
)
DEFAULT_OUT_DIR = ROOT / "data" / "spm_vocabs_v2"
OLD_MODEL = ROOT / "data" / "spm_vocabs_v1" / "spm_v1_50k_unigram.model"
MAX_SENTENCE_BYTES = 8192
LANG_RATIO = {"zh": 48, "en": 27, "ja": 25}
SAMPLE_SEED = 20261125
SAMPLE_TEXTS = {
    "zh": "数学是研究数量、结构以及空间等概念及其变化的一门学科。",
    "en": "Anarchism is a political philosophy and movement that is skeptical of authority.",
    "ja": "アンパサンドは、並立助詞「…と…」を意味する記号である。",
}
ENCODE_MARKERS = (
    "scripts/encode_spm_corpus_ext2.py",
    "encode_spm_corpus_ext2.py",
)
EXT2_TRAIN = ROOT / "data" / "spm_v1_50k_unigram_ext2_train.bin"
EXT2_VAL = ROOT / "data" / "spm_v1_50k_unigram_ext2_val.bin"
EXT2_TRAIN_TMP = ROOT / "data" / "spm_v1_50k_unigram_ext2_train.bin.tmp"
EXT2_VAL_TMP = ROOT / "data" / "spm_v1_50k_unigram_ext2_val.bin.tmp"
ENCODE_LOG = ROOT / "data" / "spm_corpus_v3" / "encode.log"


def rel(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _utf8_cut(buf: bytes, limit: int) -> int:
    """返回不超过 limit 的合法 UTF-8 切分点。"""
    if limit >= len(buf):
        return len(buf)
    i = limit
    while i > 0 and (buf[i] & 0xC0) == 0x80:
        i -= 1
    return i if i > 0 else limit


def _preferred_cut(buf: bytes, limit: int) -> int:
    end = _utf8_cut(buf, limit)
    if end >= len(buf):
        return end
    window = buf[max(0, end - 1024) : end]
    for sep in (
        b"\n",
        "。".encode(),
        "！".encode(),
        "？".encode(),
        b". ",
        b"? ",
        b"! ",
        "．".encode(),
        "、".encode(),
        b"; ",
        b", ",
        "，".encode(),
        b" ",
    ):
        pos = window.rfind(sep)
        if pos >= 0:
            cut = max(0, end - 1024) + pos + len(sep)
            cut = _utf8_cut(buf, cut)
            if cut > 0:
                return cut
    return end


def iter_wrapped_lines(path: Path, limit: int = MAX_SENTENCE_BYTES):
    with path.open("rb") as fh:
        for raw in fh:
            line = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n").strip()
            if not line:
                continue
            remain = line
            while remain:
                if len(remain) <= limit:
                    yield remain
                    break
                cut = _preferred_cut(remain, limit)
                if cut <= 0:
                    cut = _utf8_cut(remain, limit)
                chunk = remain[:cut].strip()
                if chunk:
                    yield chunk
                remain = remain[cut:].lstrip()


def _find_encode_pids() -> list[int]:
    """查找仍在跑的 ext2 编码进程，避免误伤 mid120 / 本脚本。"""
    pids: list[int] = []
    proc = Path("/proc")
    # macOS 没有 /proc，改用 ps
    import subprocess

    try:
        out = subprocess.check_output(["ps", "-ax", "-o", "pid=,command="], text=True)
    except (OSError, subprocess.CalledProcessError):
        return pids
    self_pid = os.getpid()
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid_s, cmd = line.split(None, 1)
            pid = int(pid_s)
        except ValueError:
            continue
        if pid == self_pid:
            continue
        if "train_spm_vocabs_v2.py" in cmd:
            continue
        if any(m in cmd for m in ENCODE_MARKERS) and "grep" not in cmd:
            pids.append(pid)
    return pids


def _tail_text(path: Path, n: int = 3) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def wait_for_encode(poll_seconds: int = 60) -> int:
    """若 ext2 编码仍在跑，等到它结束后再继续；失败则返回非 0，不开训词表。"""
    pids = _find_encode_pids()
    tmp_present = EXT2_TRAIN_TMP.exists() or EXT2_VAL_TMP.exists()
    if not pids and EXT2_TRAIN.is_file() and EXT2_VAL.is_file() and not tmp_present:
        print("ext2 编码已完成，开始训词表。", flush=True)
        return 0
    if not pids and tmp_present:
        print(
            "未找到 encode 进程，但临时文件仍在："
            f" {rel(EXT2_TRAIN_TMP) if EXT2_TRAIN_TMP.exists() else ''} "
            f"{rel(EXT2_VAL_TMP) if EXT2_VAL_TMP.exists() else ''}。"
            " 视为编码未完成，停止（不会杀掉任何进程，也不会开训词表）。",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if not pids and not (EXT2_TRAIN.is_file() and EXT2_VAL.is_file()):
        print(
            "未找到 encode 进程，也没有完整的 ext2 bin。停止，不开训词表。",
            file=sys.stderr,
            flush=True,
        )
        return 2

    print(
        f"ext2 编码仍在运行（pid={pids}）。等待结束后再训词表；"
        f"每 {poll_seconds}s 汇报一次，不会打断编码或 mid120。",
        flush=True,
    )
    t0 = time.perf_counter()
    while True:
        time.sleep(max(5, int(poll_seconds)))
        pids = _find_encode_pids()
        train_sz = EXT2_TRAIN_TMP.stat().st_size if EXT2_TRAIN_TMP.exists() else (
            EXT2_TRAIN.stat().st_size if EXT2_TRAIN.exists() else 0
        )
        elapsed = time.perf_counter() - t0
        tail = _tail_text(ENCODE_LOG, 1).strip()
        print(
            f"  等待编码 {elapsed/60:.1f} min  pids={pids or '-'}  "
            f"train_bin={train_sz:,}B  {tail}",
            flush=True,
        )
        if pids:
            continue
        # 进程已退出，稍等落盘
        time.sleep(3)
        if _find_encode_pids():
            continue
        if EXT2_TRAIN.is_file() and EXT2_VAL.is_file() and not EXT2_TRAIN_TMP.exists() and not EXT2_VAL_TMP.exists():
            print(
                f"ext2 编码完成：{rel(EXT2_TRAIN)} ({EXT2_TRAIN.stat().st_size:,} bytes)，"
                f"{rel(EXT2_VAL)} ({EXT2_VAL.stat().st_size:,} bytes)。开始训词表。",
                flush=True,
            )
            return 0
        print(
            "encode 进程已退出，但未看到完整的 ext2 bin（或仍有 .tmp）。"
            " 停止，不开训词表。请先检查编码日志。",
            file=sys.stderr,
            flush=True,
        )
        tail_more = _tail_text(ENCODE_LOG, 20)
        if tail_more:
            print(tail_more, file=sys.stderr, flush=True)
        return 2


def compute_targets(lang_files: dict[str, list[Path]]) -> dict:
    avail = {lang: sum(p.stat().st_size for p in files) for lang, files in lang_files.items()}
    missing = [lang for lang in LANG_RATIO if avail.get(lang, 0) <= 0]
    if missing:
        raise FileNotFoundError(f"缺少语料: {missing}")
    total_ratio = sum(LANG_RATIO.values())
    fracs = {lang: n / total_ratio for lang, n in LANG_RATIO.items()}
    max_total = min(avail[lang] / fracs[lang] for lang in LANG_RATIO)
    targets = {lang: int(max_total * fracs[lang]) for lang in LANG_RATIO}
    # 防止浮点上溢超过实际大小
    for lang in LANG_RATIO:
        targets[lang] = min(targets[lang], avail[lang])
    return {"avail": avail, "targets": targets, "fracs": fracs, "max_total": int(max_total)}


def build_train_lines(
    lang_files: dict[str, list[Path]],
    dest: Path,
    limit: int = MAX_SENTENCE_BYTES,
    seed: int = SAMPLE_SEED,
) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_path = dest.with_suffix(dest.suffix + ".meta.json")
    src_stat = {}
    for lang, files in lang_files.items():
        for p in files:
            src_stat[rel(p)] = {"size": p.stat().st_size, "mtime": int(p.stat().st_mtime), "lang": lang}
    plan = compute_targets(lang_files)
    fingerprint = {
        "sources": src_stat,
        "max_sentence_bytes": limit,
        "lang_ratio": LANG_RATIO,
        "targets": plan["targets"],
        "seed": seed,
        "status": "ok",
    }
    if dest.exists() and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            match_keys = ("sources", "max_sentence_bytes", "lang_ratio", "targets", "seed", "status")
            if all(old.get(k) == fingerprint[k] for k in match_keys):
                print(
                    f"复用已有训练行文件: {rel(dest)} ({dest.stat().st_size:,} bytes, "
                    f"lines={old.get('lines'):,})",
                    flush=True,
                )
                return old
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    per_lang = {}
    n_lines = 0
    t0 = time.perf_counter()
    print("=== 按 zh48/en27/ja25 构建训练行 ===", flush=True)
    with tmp.open("wb") as out:
        for lang in ("zh", "en", "ja"):
            files = lang_files[lang]
            avail = plan["avail"][lang]
            target = plan["targets"][lang]
            rng = random.Random(seed + sum(ord(c) for c in lang))
            kept_bytes = 0
            kept_lines = 0
            src_lines = 0
            long_src = 0
            seen_bytes = 0
            print(
                f"  {lang}: 目标 {target:,} / 可用 {avail:,} bytes "
                f"({target / avail * 100:.2f}%)  ← " + ", ".join(rel(p) for p in files),
                flush=True,
            )
            remaining_avail = avail
            remaining_target = target
            for src in files:
                for chunk in iter_wrapped_lines(src, limit=limit):
                    src_lines += 1
                    if len(chunk) >= limit:
                        long_src += 1
                    L = len(chunk)
                    take = False
                    if remaining_target > 0 and remaining_avail > 0:
                        if remaining_target >= remaining_avail:
                            take = True
                        elif rng.random() < (remaining_target / remaining_avail):
                            take = True
                    remaining_avail = max(0, remaining_avail - L)
                    seen_bytes += L
                    if take:
                        out.write(chunk)
                        out.write(b"\n")
                        kept_bytes += L + 1
                        kept_lines += 1
                        n_lines += 1
                        remaining_target = max(0, remaining_target - L)
            per_lang[lang] = {
                "avail_bytes": avail,
                "target_bytes": target,
                "kept_text_bytes": kept_bytes - kept_lines,  # 不含换行
                "kept_file_bytes": kept_bytes,
                "kept_lines": kept_lines,
                "source_wrapped_lines": src_lines,
                "source_longish_lines": long_src,
                "seen_text_bytes": seen_bytes,
                "keep_pct": round((kept_bytes - kept_lines) / avail * 100, 3) if avail else 0,
                "sources": [rel(p) for p in files],
            }
            print(
                f"    完成 {lang}: lines={kept_lines:,}  text_bytes={kept_bytes - kept_lines:,}  "
                f"keep={per_lang[lang]['keep_pct']:.2f}%",
                flush=True,
            )

    tmp.replace(dest)
    kept_total = dest.stat().st_size
    text_total = sum(v["kept_text_bytes"] for v in per_lang.values())
    lang_share = {
        lang: round(per_lang[lang]["kept_text_bytes"] / text_total * 100, 3) if text_total else 0
        for lang in per_lang
    }
    meta = {
        **fingerprint,
        "path": rel(dest),
        "bytes": kept_total,
        "lines": n_lines,
        "per_lang": per_lang,
        "lang_share_pct": lang_share,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"训练行文件: {rel(dest)}  lines={n_lines:,}  bytes={kept_total:,}  "
        f"share=zh{lang_share['zh']}/en{lang_share['en']}/ja{lang_share['ja']}  "
        f"{meta['seconds']}s",
        flush=True,
    )
    return meta


def _probe(model_path: Path) -> dict:
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    samples = {}
    for lang, text in SAMPLE_TEXTS.items():
        pieces = sp.encode(text, out_type=str)
        ids = sp.encode(text, out_type=int)
        decoded = sp.decode(ids)
        samples[lang] = {
            "text": text,
            "n_pieces": len(pieces),
            "pieces": pieces,
            "ids": ids,
            "decode_ok": decoded.replace(" ", "") == text.replace(" ", "") or decoded == text,
            "decoded": decoded,
        }
    return {
        "vocab_size": int(sp.vocab_size()),
        "unk_id": int(sp.unk_id()),
        "bos_id": int(sp.bos_id()),
        "eos_id": int(sp.eos_id()),
        "pad_id": int(sp.pad_id()),
        "samples": samples,
    }


def train_one(
    train_file: Path,
    out_dir: Path,
    vocab_size: int,
    model_type: str,
    threads: int,
    character_coverage: float,
    input_sentence_size: int,
) -> dict:
    import sentencepiece as spm

    prefix = out_dir / f"spm_v2_{vocab_size // 1000}k_{model_type}"
    model_path = Path(str(prefix) + ".model")
    vocab_path = Path(str(prefix) + ".vocab")
    # 保险：禁止任何路径落到 v1 词表目录
    v1_dir = (ROOT / "data" / "spm_vocabs_v1").resolve()
    if v1_dir in model_path.resolve().parents or model_path.resolve().parent == v1_dir:
        raise RuntimeError(f"拒绝写入旧词表目录: {model_path}")
    print(
        f"\n=== 训练 {prefix.name}  vocab_size={vocab_size} type={model_type} "
        f"input_sentence_size={input_sentence_size} threads={threads} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    kwargs = dict(
        input=str(train_file),
        model_prefix=str(prefix),
        vocab_size=int(vocab_size),
        model_type=model_type,
        character_coverage=float(character_coverage),
        byte_fallback=True,
        split_digits=True,
        train_extremely_large_corpus=True,
        shuffle_input_sentence=True,
        input_sentence_size=int(input_sentence_size),
        max_sentence_length=MAX_SENTENCE_BYTES,
        num_threads=int(threads),
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        pad_piece="<pad>",
        num_sub_iterations=2,
    )
    try:
        spm.SentencePieceTrainer.train(**kwargs)
    except RuntimeError as exc:
        if "Vocabulary size" in str(exc) or "hard_vocab_limit" in str(exc).lower():
            print(f"  首次失败（{exc}），改用 hard_vocab_limit=false 重试", flush=True)
            kwargs["hard_vocab_limit"] = False
            spm.SentencePieceTrainer.train(**kwargs)
        else:
            raise
    elapsed = round(time.perf_counter() - t0, 1)
    if not model_path.exists():
        raise RuntimeError(f"训练结束但未找到 {rel(model_path)}")
    probe = _probe(model_path)
    print(
        f"完成 {prefix.name}: vocab={probe['vocab_size']}  {elapsed}s  "
        f"unk/bos/eos/pad={probe['unk_id']}/{probe['bos_id']}/{probe['eos_id']}/{probe['pad_id']}  "
        f"sample pieces zh/en/ja="
        f"{probe['samples']['zh']['n_pieces']}/"
        f"{probe['samples']['en']['n_pieces']}/"
        f"{probe['samples']['ja']['n_pieces']}",
        flush=True,
    )
    return {
        "name": prefix.name,
        "model_type": model_type,
        "requested_vocab_size": vocab_size,
        "model_path": rel(model_path),
        "vocab_path": rel(vocab_path),
        "bytes_model": model_path.stat().st_size,
        "bytes_vocab": vocab_path.stat().st_size if vocab_path.exists() else 0,
        "seconds": elapsed,
        "hard_vocab_limit": kwargs.get("hard_vocab_limit", True),
        "character_coverage": character_coverage,
        "input_sentence_size": int(input_sentence_size),
        **probe,
    }


def _sample_docs(paths: list[Path], n: int, seed: int) -> list[str]:
    """从若干大文件等间隔取约 n 条非空行（不去把整个文件读进内存）。"""
    if n <= 0 or not paths:
        return []
    # 按文件大小分配条数
    sizes = [p.stat().st_size for p in paths]
    total = sum(sizes) or 1
    out: list[str] = []
    rng = random.Random(seed)
    for path, size in zip(paths, sizes):
        want = max(1, round(n * size / total))
        if size <= 0:
            continue
        offsets = sorted(rng.randrange(size) for _ in range(want))
        with path.open("rb") as fh:
            for off in offsets:
                fh.seek(off)
                if off > 0:
                    fh.readline()  # 对齐到下一行
                raw = fh.readline()
                if not raw:
                    fh.seek(0)
                    raw = fh.readline()
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    # 过长则截一段，避免极端文档拖慢比较
                    if len(line) > 4000:
                        line = line[:4000]
                    out.append(line)
    return out[: n + n // 10]


def compare_models(new_model: Path, old_model: Path, lang_files: dict[str, list[Path]], sample_per_lang: int = 4000) -> dict:
    import sentencepiece as spm

    if not old_model.is_file():
        return {"skipped": True, "reason": f"找不到旧词表 {rel(old_model)}"}
    new_sp = spm.SentencePieceProcessor(model_file=str(new_model))
    old_sp = spm.SentencePieceProcessor(model_file=str(old_model))
    report: dict = {
        "old_model": rel(old_model),
        "new_model": rel(new_model),
        "sample_per_lang": sample_per_lang,
        "languages": {},
    }
    print("\n=== 旧词表 vs 新词表（抽样比较） ===", flush=True)
    for lang in ("zh", "en", "ja"):
        docs = _sample_docs(lang_files[lang], sample_per_lang, seed=SAMPLE_SEED + 17)
        stats = {}
        for tag, sp in (("old", old_sp), ("new", new_sp)):
            tokens = 0
            unks = 0
            chars = 0
            for text in docs:
                ids = sp.encode(text, out_type=int)
                tokens += len(ids)
                unks += sum(1 for i in ids if i == sp.unk_id())
                chars += len(text)
            stats[tag] = {
                "docs": len(docs),
                "chars": chars,
                "tokens": tokens,
                "unks": unks,
                "unk_rate": round(unks / tokens, 8) if tokens else 0.0,
                "chars_per_token": round(chars / tokens, 4) if tokens else 0.0,
                "tokens_per_1000_chars": round(tokens / chars * 1000, 2) if chars else 0.0,
            }
        report["languages"][lang] = stats
        o, n = stats["old"], stats["new"]
        print(
            f"  {lang}: docs={len(docs):,}  "
            f"old tok/1kch={o['tokens_per_1000_chars']} unk={o['unk_rate']:.6%}  |  "
            f"new tok/1kch={n['tokens_per_1000_chars']} unk={n['unk_rate']:.6%}  |  "
            f"chars/tok {o['chars_per_token']}→{n['chars_per_token']}",
            flush=True,
        )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练 v2 50k Unigram SentencePiece 词表")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--threads", type=int, default=4, help="SentencePiece 训练线程数（默认 4，给 mid120 留余量）")
    p.add_argument("--character-coverage", type=float, default=0.9995)
    p.add_argument(
        "--input-sentence-size",
        type=int,
        default=8_000_000,
        help="SPM 随机抽取的训练句数；0 表示全量（约 15GB，32GB 机器上不建议与 mid120 同时跑）",
    )
    p.add_argument("--skip-lines", action="store_true", help="假定训练行文件已存在")
    p.add_argument("--wait-encode", action="store_true", help="若 ext2 编码仍在跑，先等它结束再训")
    p.add_argument("--wait-poll", type=int, default=60)
    p.add_argument("--skip-compare", action="store_true")
    p.add_argument("--compare-per-lang", type=int, default=4000)
    return p.parse_args()


def collect_lang_files() -> dict[str, list[Path]]:
    lang_files: dict[str, list[Path]] = {lang: [] for lang in LANG_RATIO}
    missing = []
    for corpus_dir in CORPUS_DIRS:
        for lang in LANG_RATIO:
            path = corpus_dir / f"{lang}.txt"
            if path.is_file():
                lang_files[lang].append(path)
            else:
                missing.append(rel(path))
    if missing:
        raise FileNotFoundError("缺少语料: " + ", ".join(missing))
    return lang_files


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_dir = out_dir.resolve()
    v1_dir = (ROOT / "data" / "spm_vocabs_v1").resolve()
    if out_dir == v1_dir or v1_dir in out_dir.parents:
        print("拒绝输出到 data/spm_vocabs_v1/", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== train_spm_vocabs_v2 ===", flush=True)
    print(f"out_dir={rel(out_dir)}", flush=True)
    print(
        f"threads={args.threads} coverage={args.character_coverage} "
        f"input_sentence_size={args.input_sentence_size}",
        flush=True,
    )
    print("corpus=" + ", ".join(rel(p) for p in CORPUS_DIRS), flush=True)

    if args.wait_encode:
        rc = wait_for_encode(poll_seconds=args.wait_poll)
        if rc != 0:
            return rc

    try:
        lang_files = collect_lang_files()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    train_lines = out_dir / "train_lines.txt"
    t0 = time.perf_counter()
    if args.skip_lines:
        if not train_lines.exists():
            print(f"缺少 {rel(train_lines)}", file=sys.stderr)
            return 2
        lines_meta = {
            "path": rel(train_lines),
            "bytes": train_lines.stat().st_size,
            "status": "skipped_build",
        }
    else:
        lines_meta = build_train_lines(lang_files, train_lines)

    results = []
    errors = []
    try:
        results.append(
            train_one(
                train_lines,
                out_dir,
                vocab_size=50000,
                model_type="unigram",
                threads=args.threads,
                character_coverage=args.character_coverage,
                input_sentence_size=args.input_sentence_size,
            )
        )
    except Exception as exc:
        print(f"[错误] 50k unigram: {exc}", file=sys.stderr, flush=True)
        errors.append({"vocab_size": 50000, "model_type": "unigram", "error": str(exc)})

    compare = None
    if results and not args.skip_compare:
        try:
            compare = compare_models(
                ROOT / results[0]["model_path"],
                OLD_MODEL,
                lang_files,
                sample_per_lang=args.compare_per_lang,
            )
        except Exception as exc:
            print(f"[警告] 词表比较失败: {exc}", file=sys.stderr, flush=True)
            compare = {"error": str(exc)}

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "corpus_dirs": [rel(p) for p in CORPUS_DIRS],
        "out_dir": rel(out_dir),
        "train_lines": lines_meta,
        "lang_ratio": LANG_RATIO,
        "settings": {
            "character_coverage": args.character_coverage,
            "byte_fallback": True,
            "split_digits": True,
            "train_extremely_large_corpus": True,
            "max_sentence_length": MAX_SENTENCE_BYTES,
            "threads": args.threads,
            "input_sentence_size": args.input_sentence_size,
            "shuffle_input_sentence": True,
            "num_sub_iterations": 2,
            "special_tokens": {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3},
        },
        "models": results,
        "compare": compare,
        "errors": errors,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "note": "仅词表，供下次 300M 使用；未接入模型训练，未重编码正式 bin。未改动 data/spm_vocabs_v1/。",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 ===", flush=True)
    for item in results:
        print(
            f"{item['name']}: vocab={item['vocab_size']}  {item['seconds']}s  → {item['model_path']}",
            flush=True,
        )
    print(f"manifest: {rel(manifest_path)}", flush=True)
    print(f"elapsed: {manifest['elapsed_seconds']}s", flush=True)
    return 0 if not errors else 2


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code or 0))
