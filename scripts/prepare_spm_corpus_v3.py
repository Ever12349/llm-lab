#!/usr/bin/env python3
"""准备 spm_corpus_v3：在 v1+v2 之外再采集一批高质量中英日语料。

只写 data/spm_corpus_v3/（或冒烟目录 data/spm_corpus_v3_smoke/），
不改写 v1/v2 文本、现用编码 bin、词表与 checkpoints。
开始前把 data/spm_corpus_v1 与 data/spm_corpus_v2 的文档 hash 装入 seen。
parts 与 .partial 支持中断续跑。某个来源失败时，由同一语言的其他高质量来源补足，并记入 manifest。

目标：合并 v1+v2+v3 后，训练集约 36 亿 token，配比中文 48% / 英文 27% / 日文 25%。
此处预算按 50k Unigram 的经验 tok/byte 换算成新增文本字节（含 10% 验证集）。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
MIB = 1024**2

DEFAULT_OUT = ROOT / "data" / "spm_corpus_v3"
DEFAULT_V1 = ROOT / "data" / "spm_corpus_v1"
DEFAULT_V2 = ROOT / "data" / "spm_corpus_v2"
SMOKE_OUT = ROOT / "data" / "spm_corpus_v3_smoke"
STORIES_ZH = ROOT / "data" / "seed_v2_zh_hq_v2" / "stories_zh.txt"

# 经验值来自 ext 编码（50k Unigram）：tokens / UTF-8 bytes
TOK_PER_BYTE = {"zh": 0.2367, "en": 0.2408, "ja": 0.1949}
TRAIN_RATIO = 0.9

# 合并后训练集目标（token）
FINAL_TRAIN_TARGETS = {"zh": 1_728_000_000, "en": 972_000_000, "ja": 900_000_000}
EXISTING_TRAIN = {"zh": 712_717_892, "en": 485_519_850, "ja": 445_727_508}


def _train_tokens_to_bytes(lang: str, train_tokens: int) -> int:
    total = train_tokens / TRAIN_RATIO
    return int(total / TOK_PER_BYTE[lang])


NEW_TRAIN_TOKENS = {
    lang: FINAL_TRAIN_TARGETS[lang] - EXISTING_TRAIN[lang] for lang in FINAL_TRAIN_TARGETS
}
TARGETS = {lang: _train_tokens_to_bytes(lang, tok) for lang, tok in NEW_TRAIN_TOKENS.items()}

# 各 part 的优先预算；fineweb 作该语言最后补足。
BUDGETS = {
    "zh_stories": _train_tokens_to_bytes("zh", 15_000_000),
    "zh_wikisource": _train_tokens_to_bytes("zh", 400_000_000),
    "zh_wiki": _train_tokens_to_bytes("zh", 150_000_000),
    "zh_cosmopedia": _train_tokens_to_bytes("zh", 300_000_000),
    "zh_fineweb_edu": _train_tokens_to_bytes("zh", 150_000_000),
    "en_wiki": _train_tokens_to_bytes("en", 200_000_000),
    "en_gutenberg": _train_tokens_to_bytes("en", 220_000_000),
    "en_qa": _train_tokens_to_bytes("en", 40_000_000),
    "en_fineweb_edu": _train_tokens_to_bytes("en", 26_000_000),
    "ja_aozora": _train_tokens_to_bytes("ja", 4_000_000),
    "ja_wiki": _train_tokens_to_bytes("ja", 160_000_000),
    "ja_llmjp": _train_tokens_to_bytes("ja", 160_000_000),
    "ja_fineweb_edu": _train_tokens_to_bytes("ja", 130_000_000),
}

FILLER_KEYS = {"zh_fineweb_edu", "en_fineweb_edu", "ja_fineweb_edu"}
# 某源不足时，按此顺序给同一语言补量（先高质量，网页放最后）
FALLBACK_ORDER = {
    "zh": ["zh_wikisource", "zh_cosmopedia", "zh_wiki", "zh_fineweb_edu"],
    "en": ["en_gutenberg", "en_wiki", "en_qa", "en_fineweb_edu"],
    "ja": ["ja_llmjp", "ja_wiki", "ja_aozora", "ja_fineweb_edu"],
}
ASSEMBLIES = {
    "zh": ["zh_stories", "zh_wikisource", "zh_wiki", "zh_cosmopedia", "zh_fineweb_edu"],
    "en": ["en_wiki", "en_gutenberg", "en_qa", "en_fineweb_edu"],
    "ja": ["ja_aozora", "ja_wiki", "ja_llmjp", "ja_fineweb_edu"],
}

LLMJP_SUBSETS = ["ja_kaken", "ja_kokkai_giji", "ja_e-gov"]
LLMJP_PROJECT = "datasets/llm-jp-corpus-v4"
LLMJP_API = "https://gitlab.llm-jp.nii.ac.jp/api/v4/projects/" + urllib.parse.quote(
    LLMJP_PROJECT, safe=""
)
LLMJP_RAW = "https://gitlab.llm-jp.nii.ac.jp/datasets/llm-jp-corpus-v4/-/raw/main/{path}"

PARQUET_PREFIX = {
    ("opencsg/chinese-fineweb-edu-v2", None): "data",
    ("HuggingFaceFW/fineweb-edu", "sample-10BT"): "sample/10BT",
    ("hotchpotch/fineweb-2-edu-japanese", "sample_10BT"): "sample_10BT",
    ("wikimedia/wikipedia", "20231101.en"): "20231101.en",
    ("wikimedia/wikipedia", "20231101.ja"): "20231101.ja",
    ("wikimedia/wikipedia", "20231101.zh"): "20231101.zh",
    ("JosephusCheung/wikisource_zh_hans", None): "",
    ("opencsg/chinese-cosmopedia", None): "data",
    ("common-pile/project_gutenberg_filtered", None): "",
    ("HuggingFaceTB/cosmopedia", "wikihow"): "data/wikihow",
    ("HuggingFaceTB/cosmopedia", "openstax"): "data/openstax",
    ("HuggingFaceTB/cosmopedia", "khanacademy"): "data/khanacademy",
    ("HuggingFaceH4/stack-exchange-preferences", None): "data",
}

COSMO_PREFERRED = {
    "college textbook",
    "middle school textbook",
    "wikihow",
    "大学教科书",
    "中学教科书",
    "textbook",
    "openstax",
    "khanacademy",
}
COSMO_BLOCKED = {"preschool story", "幼儿故事", "preschool"}

PROTECTED_PREFIXES = (
    "data/spm_corpus_v1/",
    "data/spm_corpus_v1",
    "data/spm_corpus_v2/",
    "data/spm_corpus_v2",
    "data/spm_vocabs_v1/",
    "data/spm_vocabs_v1",
    "checkpoints/",
    "checkpoints",
    "data/spm_v1_50k_unigram_train.bin",
    "data/spm_v1_50k_unigram_val.bin",
    "data/spm_v1_50k_unigram_smoke_train.bin",
    "data/spm_v1_50k_unigram_smoke_val.bin",
    "data/spm_v1_50k_unigram_ext_train.bin",
    "data/spm_v1_50k_unigram_ext_val.bin",
    "data/tokens_meta_spm_v1_50k_unigram.json",
    "data/tokens_meta_spm_v1_50k_unigram_ext.json",
    "data/seed_v2_zh_hq_v2_train.bin",
    "data/seed_v2_zh_hq_v2_val.bin",
)

SHARD_SLEEP_SEC = 1.0
CHUNK_CHARS = 16_000


def rel(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _load_v2_mod():
    import importlib.util

    path = ROOT / "scripts" / "prepare_spm_corpus_v2.py"
    spec = importlib.util.spec_from_file_location("prepare_spm_corpus_v2", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


V2 = _load_v2_mod()
V1 = V2.V1


def _assert_safe_path(path: Path, *, kind: str = "path") -> Path:
    resolved = path.resolve()
    try:
        rel_s = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"拒绝：{kind} 不在项目内: {path.name}")
    for prefix in PROTECTED_PREFIXES:
        if rel_s == prefix or rel_s.startswith(prefix.rstrip("/") + "/"):
            raise SystemExit(f"拒绝：{kind} 命中保护路径 {prefix}")
    return resolved


def _assert_safe_out_dir(out_dir: Path) -> Path:
    resolved = _assert_safe_path(out_dir, kind="out-dir")
    if "spm_corpus_v1" in resolved.parts or "spm_corpus_v2" in resolved.parts:
        raise SystemExit("拒绝：out-dir 不能位于 data/spm_corpus_v1 或 data/spm_corpus_v2")
    return resolved


def _scale(d: dict[str, int], frac: float) -> dict[str, int]:
    if frac >= 0.999:
        return dict(d)
    return {k: max(64 * 1024, int(v * frac)) for k, v in d.items()}


class StopFlag:
    """消费者写满预算后立刻置位；生产者在每篇/每个分片下载前检查。"""

    def __init__(self) -> None:
        self._ev = threading.Event()

    def set(self) -> None:
        self._ev.set()

    def is_set(self) -> bool:
        return self._ev.is_set()

    def __call__(self) -> bool:
        return self._ev.is_set()


# _write_docs 进入时设置，供已创建但尚未启动的生成器在第一次 next() 时读取。
_CURRENT_STOP: Optional[StopFlag] = None


def _active_stop() -> Optional[StopFlag]:
    return _CURRENT_STOP


def _complete_size(size: int, budget: int) -> bool:
    return budget > 0 and size >= int(budget * 0.98)


def _part_complete(path: Path, budget: int) -> bool:
    return path.is_file() and _complete_size(path.stat().st_size, budget)


def _partial_path(out_path: Path) -> Path:
    return out_path.with_suffix(out_path.suffix + ".partial")


def _finalize_complete_part(out_path: Path, budget: int) -> Optional[dict]:
    """若正式文件或 .partial 已达预算（>=98%），把 partial 改名为正式 .txt。

    不删除任何已有数据：只在需要时用 rename 把写满的 .partial 变成正式文件。
    """
    tmp = _partial_path(out_path)
    if _part_complete(out_path, budget):
        return {
            "path": rel(out_path),
            "bytes": out_path.stat().st_size,
            "from": "txt",
        }
    if _part_complete(tmp, budget):
        print(
            f"   已有 {rel(tmp)} {tmp.stat().st_size:,} bytes，达到预算 98%，"
            f"改名为 {rel(out_path)}",
            flush=True,
        )
        tmp.replace(out_path)
        return {
            "path": rel(out_path),
            "bytes": out_path.stat().st_size,
            "from": "partial",
        }
    return None


def _close_iterable(it) -> None:
    close = getattr(it, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _chunk_text(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    if len(text) <= limit * 1.5:
        return [text]
    paras = [p for p in text.split("\n\n") if p.strip()]
    if not paras:
        return [text[i : i + limit] for i in range(0, len(text), limit)]
    chunks: list[str] = []
    buf: list[str] = []
    n = 0
    for p in paras:
        if buf and n + len(p) + 2 > limit:
            chunks.append("\n\n".join(buf))
            buf, n = [], 0
        if len(p) > limit * 2:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, n = [], 0
            for i in range(0, len(p), limit):
                chunks.append(p[i : i + limit])
            continue
        buf.append(p)
        n += len(p) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return [c for c in chunks if c.strip()]


def _write_docs(
    out_path: Path,
    docs: Iterable[str],
    byte_budget: int,
    *,
    seen: set,
    min_chars: int,
    accept: Optional[Callable[[str], bool]] = None,
    label: str = "",
    resume: bool = True,
    chunk_long: bool = False,
    stop: Optional[StopFlag] = None,
) -> dict:
    """可续跑写入。写满预算后立刻置位 stop 并关闭生产者，不再继续下载。"""
    _assert_safe_path(out_path, kind="write")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _partial_path(out_path)
    _assert_safe_path(tmp, kind="write")
    stop = stop or StopFlag()
    global _CURRENT_STOP
    prev_stop = _CURRENT_STOP
    _CURRENT_STOP = stop

    started = time.perf_counter()
    docs_kept = 0
    docs_seen = 0
    docs_dup = 0
    docs_drop = 0
    nbytes = 0
    resumed_from = 0
    finalized_early = False

    if resume:
        already = _finalize_complete_part(out_path, byte_budget)
        src = out_path if already else None
        if src is None and tmp.is_file() and tmp.stat().st_size > 0:
            src = tmp
        if src is not None and src.is_file():
            if already:
                print(
                    f"   续跑：{rel(src)} 已达预算，不再下载，只装入 hash",
                    flush=True,
                )
            else:
                print(f"   续跑 {rel(src)}（已有 {src.stat().st_size:,} bytes）", flush=True)
            for doc in V1._iter_local_docs(src):
                V2._add_seen(doc, seen)
                docs_kept += 1
            nbytes = src.stat().st_size
            resumed_from = nbytes
            if already or _complete_size(nbytes, byte_budget):
                finalized_early = True

    if finalized_early:
        stop.set()
        _close_iterable(docs)
        _CURRENT_STOP = prev_stop
        if tmp.is_file() and _complete_size(tmp.stat().st_size, byte_budget):
            if not out_path.is_file():
                tmp.replace(out_path)
        return {
            "path": rel(out_path),
            "docs_seen": 0,
            "docs_kept": docs_kept,
            "docs_dup": 0,
            "docs_drop": 0,
            "bytes": out_path.stat().st_size,
            "resumed_bytes": resumed_from,
            "seconds": round(time.perf_counter() - started, 1),
            "status": "ok",
            "note": "already complete (>=98% budget); skipped further download",
        }

    mode = "a" if resumed_from > 0 else "w"
    last_print = started
    done = False
    try:
        with tmp.open(mode, encoding="utf-8") as f:
            for raw in docs:
                if stop.is_set():
                    break
                pieces = _chunk_text(raw) if chunk_long else [raw]
                for piece in pieces:
                    docs_seen += 1
                    text = V1._clean_text(piece)
                    if len(text) < min_chars:
                        docs_drop += 1
                        continue
                    if accept is not None and not accept(text):
                        docs_drop += 1
                        continue
                    if V2._is_dup(text, seen):
                        docs_dup += 1
                        continue
                    extra = V1._byte_len(text) + 2
                    if nbytes + extra > byte_budget and docs_kept > 0:
                        remain = byte_budget - nbytes
                        if extra > max(8 * MIB, byte_budget * 0.05) and remain > 64 * 1024:
                            docs_drop += 1
                            continue
                        if remain < 64 * 1024 or extra > remain:
                            # 剩余额度已不够放下下一篇，必须结束整个来源
                            docs_seen -= 1
                            done = True
                            break
                    if extra > byte_budget and docs_kept == 0:
                        raw_bytes = text.encode("utf-8")[:byte_budget]
                        text = raw_bytes.decode("utf-8", errors="ignore").rsplit("\n", 1)[0]
                        if len(text) < min_chars:
                            done = True
                            break
                        extra = V1._byte_len(text) + 2
                    V2._add_seen(text, seen)
                    f.write(text)
                    f.write("\n\n")
                    nbytes += extra
                    docs_kept += 1
                    now = time.perf_counter()
                    if docs_kept % 1000 == 0 or nbytes >= byte_budget or now - last_print >= 30:
                        if docs_kept % 200 == 0:
                            f.flush()
                        elapsed = now - started
                        rate = (nbytes - resumed_from) / elapsed if elapsed else 0
                        print(
                            f"   {label}: kept={docs_kept:,} bytes={nbytes:,}/"
                            f"{byte_budget:,} ({100 * nbytes / byte_budget:5.1f}%) "
                            f"drop={docs_drop:,} dup={docs_dup:,} "
                            f"{rate / MIB:,.2f} MiB/s",
                            flush=True,
                        )
                        last_print = now
                    if nbytes >= byte_budget or _complete_size(nbytes, byte_budget):
                        done = True
                        break
                if done:
                    stop.set()
                    break
            f.flush()
    finally:
        stop.set()
        _close_iterable(docs)
        _CURRENT_STOP = prev_stop
    tmp.replace(out_path)
    return {
        "path": rel(out_path),
        "docs_seen": docs_seen,
        "docs_kept": docs_kept,
        "docs_dup": docs_dup,
        "docs_drop": docs_drop,
        "bytes": out_path.stat().st_size,
        "resumed_bytes": resumed_from,
        "seconds": round(time.perf_counter() - started, 1),
        "status": "ok",
    }


def _list_repo_files(hf_id: str, prefix: str, suffixes: tuple[str, ...]) -> list[str]:
    from huggingface_hub import list_repo_tree

    paths: list[str] = []
    kwargs = {"repo_id": hf_id, "repo_type": "dataset", "recursive": True}
    if prefix:
        kwargs["path_in_repo"] = prefix
    for item in list_repo_tree(**kwargs):
        path = getattr(item, "path", "") or ""
        name = path.rsplit("/", 1)[-1]
        if name.startswith("test-") or name.startswith("."):
            continue
        if any(path.endswith(suf) for suf in suffixes):
            paths.append(path)
    paths.sort()
    return paths


def _iter_parquet_or_json_texts(
    local: Path,
    text_field: str,
    *,
    score_field: Optional[str] = None,
    min_score: Optional[float] = None,
    extra_ok: Optional[Callable[[dict], bool]] = None,
    text_builder: Optional[Callable[[dict], Optional[str]]] = None,
):
    name = local.name.lower()
    if name.endswith(".parquet"):
        yield from V2._iter_parquet_texts(
            local,
            text_field,
            score_field=score_field,
            min_score=min_score,
            extra_ok=extra_ok,
        )
        return
    opener: Callable
    if name.endswith(".gz"):
        opener = gzip.open
    else:
        opener = open
    with opener(local, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ex = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ex, dict):
                continue
            if extra_ok is not None and not extra_ok(ex):
                continue
            if score_field and min_score is not None:
                try:
                    score = float(ex.get(score_field))
                except (TypeError, ValueError):
                    continue
                if score < min_score:
                    continue
            if text_builder is not None:
                raw = text_builder(ex) or ""
            else:
                raw = ex.get(text_field) or ""
            if isinstance(raw, str) and raw.strip():
                yield raw


def _iter_hf_files(
    hf_id: str,
    config: Optional[str],
    split: str,
    text_field: str,
    *,
    score_field: Optional[str] = None,
    min_score: Optional[float] = None,
    extra_ok: Optional[Callable[[dict], bool]] = None,
    text_builder: Optional[Callable[[dict], Optional[str]]] = None,
    label: str = "",
    prefer_stream: bool = False,
    should_stop: Optional[Callable[[], bool]] = None,
):
    from huggingface_hub import hf_hub_download

    should_stop = should_stop or _active_stop()

    def _stopped() -> bool:
        return bool(should_stop and should_stop())

    prefix = PARQUET_PREFIX.get((hf_id, config))
    suffixes = (".parquet", ".jsonl", ".jsonl.gz", ".json.gz")
    paths: list[str] = []
    if not prefer_stream:
        tried = []
        candidates = []
        if prefix is not None:
            candidates.append(prefix)
        if config:
            candidates.extend([config, f"data/{config}", f"{config}/train", ""])
        else:
            candidates.extend(["data", ""])
        seen_c = set()
        for pref in candidates:
            if pref in seen_c:
                continue
            seen_c.add(pref)
            tried.append(pref)
            try:
                found = _list_repo_files(hf_id, pref, suffixes)
            except Exception as e:
                print(
                    f"   {label}: 列出 {hf_id}:{pref or '(root)'} 失败: {type(e).__name__}: {e}",
                    flush=True,
                )
                continue
            if found:
                paths = found
                break
        if not paths:
            print(
                f"   {label}: 未找到可分片文件（尝试 {tried}），回退流式",
                flush=True,
            )
    if paths:
        print(f"   {label}: 共 {len(paths)} 个分片，将逐片下载后本地读取", flush=True)
        total = 0
        last = time.perf_counter()
        try:
            for i, rel_path in enumerate(paths, 1):
                if _stopped():
                    print(f"   {label}: 已达预算，停止后续分片下载（{i}/{len(paths)}）", flush=True)
                    return
                print(f"   {label}: 准备分片 {i}/{len(paths)} {rel_path}", flush=True)
                local = Path(
                    hf_hub_download(
                        repo_id=hf_id,
                        filename=rel_path,
                        repo_type="dataset",
                        resume_download=True,
                    )
                )
                if _stopped():
                    print(f"   {label}: 已达预算，丢弃刚完成的分片下载并不再扫描", flush=True)
                    return
                size = local.stat().st_size
                print(f"   {label}: 读取 {rel_path} ({size / MIB:.1f} MiB)", flush=True)
                n_shard = 0
                for raw in _iter_parquet_or_json_texts(
                    local,
                    text_field,
                    score_field=score_field,
                    min_score=min_score,
                    extra_ok=extra_ok,
                    text_builder=text_builder,
                ):
                    if _stopped():
                        print(f"   {label}: 已达预算，停止预过滤", flush=True)
                        return
                    total += 1
                    n_shard += 1
                    now = time.perf_counter()
                    if total % 2000 == 0 or now - last >= 30:
                        print(
                            f"   {label}: 已通过预过滤 {total:,} 篇（分片 {i}/{len(paths)}）",
                            flush=True,
                        )
                        last = now
                    yield raw
                if _stopped():
                    return
                print(
                    f"   {label}: 分片 {rel_path} 完成，本片 {n_shard:,} 篇，累计 {total:,}",
                    flush=True,
                )
                time.sleep(SHARD_SLEEP_SEC)
        except GeneratorExit:
            print(f"   {label}: 消费者已停止，结束下载", flush=True)
            raise
        return

    n = 0
    last = time.perf_counter()
    kwargs = {}
    if score_field or extra_ok is not None or text_builder is not None:
        # 流式时需要整行记录
        pass
    for doc in _iter_hf_stream(
        hf_id,
        config,
        split,
        text_field,
        score_field=score_field,
        min_score=min_score,
        extra_ok=extra_ok,
        text_builder=text_builder,
        should_stop=should_stop,
    ):
        if _stopped():
            print(f"   {label}: 已达预算，停止流式读取", flush=True)
            return
        n += 1
        now = time.perf_counter()
        if n % 2000 == 0 or now - last >= 30:
            print(f"   {label}: 已通过预过滤 {n:,} 篇（流式）", flush=True)
            last = now
        yield doc


def _iter_hf_stream(
    hf_id: str,
    config: Optional[str],
    split: str,
    text_field: str,
    *,
    score_field: Optional[str] = None,
    min_score: Optional[float] = None,
    extra_ok: Optional[Callable[[dict], bool]] = None,
    text_builder: Optional[Callable[[dict], Optional[str]]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
):
    from datasets import load_dataset

    should_stop = should_stop or _active_stop()

    kw = {"split": split, "streaming": True}
    if config:
        ds = load_dataset(hf_id, config, **kw)
    else:
        ds = load_dataset(hf_id, **kw)
    for ex in ds:
        if should_stop and should_stop():
            return
        if not isinstance(ex, dict):
            continue
        if extra_ok is not None and not extra_ok(ex):
            continue
        if score_field and min_score is not None:
            try:
                score = float(ex.get(score_field))
            except (TypeError, ValueError):
                continue
            if score < min_score:
                continue
        if text_builder is not None:
            raw = text_builder(ex) or ""
        else:
            raw = ex.get(text_field) or ""
        if isinstance(raw, str) and raw.strip():
            yield raw


def _http_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-lab-corpus-v3"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: int = 600) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.is_file() else 0
    headers = {"User-Agent": "llm-lab-corpus-v3"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            mode = "ab" if existing and resp.status == 206 else "wb"
            if mode == "wb":
                existing = 0
            with tmp.open(mode) as f:
                while True:
                    chunk = resp.read(8 * MIB)
                    if not chunk:
                        break
                    f.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code == 416 and tmp.is_file() and tmp.stat().st_size > 0:
            pass
        else:
            raise
    # Git LFS pointer 很小，需要跟真实文件区分
    if tmp.is_file() and 0 < tmp.stat().st_size < 1024:
        head = tmp.read_text(encoding="utf-8", errors="ignore")
        if head.startswith("version https://git-lfs.github.com/spec/v1"):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Git LFS pointer only: {url}")
    tmp.replace(dest)
    return dest


def _list_gitlab_files(subdir: str) -> list[str]:
    url = f"{LLMJP_API}/repository/tree?path={urllib.parse.quote(subdir)}&per_page=100&ref=main"
    items = _http_json(url)
    paths = []
    for it in items:
        if it.get("type") == "blob" and str(it.get("path", "")).endswith(".jsonl.gz"):
            paths.append(it["path"])
    paths.sort()
    return paths


def _iter_jsonl_gz(path: Path, text_field: str = "text"):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ex = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw = ex.get(text_field) if isinstance(ex, dict) else ""
            if isinstance(raw, str) and raw.strip():
                yield raw


def _iter_llmjp_official(
    cache_dir: Path,
    label: str,
    should_stop: Optional[Callable[[], bool]] = None,
):
    should_stop = should_stop or _active_stop()
    errors = []
    for subset in LLMJP_SUBSETS:
        if should_stop and should_stop():
            print(f"   {label}: 已达预算，停止 GitLab 下载", flush=True)
            return
        subdir = f"ja/{subset}"
        print(f"   {label}: GitLab 列出 {subdir}", flush=True)
        try:
            paths = _list_gitlab_files(subdir)
        except Exception as e:
            msg = f"{subdir}: list failed: {type(e).__name__}: {e}"
            print(f"   {label}: {msg}", flush=True)
            errors.append(msg)
            continue
        if not paths:
            errors.append(f"{subdir}: no jsonl.gz")
            continue
        for i, repo_path in enumerate(paths, 1):
            if should_stop and should_stop():
                print(f"   {label}: 已达预算，停止后续 GitLab 分片", flush=True)
                return
            dest = cache_dir / repo_path
            if dest.is_file() and dest.stat().st_size > 2048:
                print(
                    f"   {label}: 使用缓存 {rel(dest)} ({dest.stat().st_size / MIB:.1f} MiB)",
                    flush=True,
                )
            else:
                url = LLMJP_RAW.format(path=repo_path)
                print(
                    f"   {label}: 下载 {repo_path} ({i}/{len(paths)}) {url}",
                    flush=True,
                )
                try:
                    _download_file(url, dest)
                except Exception as e:
                    msg = f"{repo_path}: {type(e).__name__}: {e}"
                    print(f"   {label}: {msg}", flush=True)
                    errors.append(msg)
                    continue
                time.sleep(SHARD_SLEEP_SEC)
            n = 0
            for raw in _iter_jsonl_gz(dest):
                if should_stop and should_stop():
                    return
                n += 1
                yield raw
            print(f"   {label}: {repo_path} 完成，本片 {n:,} 篇", flush=True)
    if errors:
        print(f"   {label}: GitLab 部分失败: {'; '.join(errors)}", flush=True)


def _cosmo_style(ex: dict) -> str:
    for key in ("format", "style", "data_format", "prompt_type", "type", "category", "kind"):
        val = ex.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return ""


def _cosmo_ok(ex: dict) -> bool:
    style = _cosmo_style(ex)
    if not style:
        return True
    if any(b in style for b in COSMO_BLOCKED):
        return False
    if COSMO_PREFERRED and any(p in style for p in COSMO_PREFERRED):
        return True
    # 未识别风格时保留，避免字段名变化导致全丢
    if not any(p in style for p in ("story", "故事")):
        return True
    return "textbook" in style or "wikihow" in style or "教程" in style


def _qa_text(ex: dict) -> Optional[str]:
    candidates = [
        ("question", "answer"),
        ("question", "chosen"),
        ("prompt", "response"),
        ("query", "response"),
        ("instruction", "output"),
        ("input", "output"),
        ("title", "text"),
    ]
    for qk, ak in candidates:
        q, a = ex.get(qk), ex.get(ak)
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            return q.strip() + "\n\n" + a.strip()
    text = ex.get("text")
    if isinstance(text, str) and text.strip():
        return text
    return None


# ----- source preparers -----


def prepare_zh_stories(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    if not STORIES_ZH.is_file():
        return {
            "path": rel(out_path),
            "status": "skipped",
            "error": f"missing {rel(STORIES_ZH)}",
            "bytes": 0,
            "docs_kept": 0,
        }
    clean = V1._load_clean_zh()

    def accept(text: str) -> bool:
        text = V1._zh_to_simplified(text)
        return clean.classify(text, min_chars=min_chars, min_cjk=40) == "keep"

    def docs():
        print(
            f"   读取本地故事 {rel(STORIES_ZH)} ({STORIES_ZH.stat().st_size / MIB:.1f} MiB)",
            flush=True,
        )
        for doc in V1._iter_local_docs(STORIES_ZH):
            yield V1._zh_to_simplified(doc)

    return _write_docs(
        out_path,
        docs(),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=accept,
        label="zh_stories",
    )


def prepare_zh_wikisource(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    clean = V1._load_clean_zh()

    def accept(text: str) -> bool:
        text = V1._zh_to_simplified(text)
        return clean.classify(text, min_chars=min_chars, min_cjk=40) == "keep"

    print("   下载 JosephusCheung/wikisource_zh_hans", flush=True)
    return _write_docs(
        out_path,
        (
            V1._zh_to_simplified(doc)
            for doc in _iter_hf_files(
                "JosephusCheung/wikisource_zh_hans",
                None,
                "train",
                "text",
                label="zh_wikisource",
            )
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=accept,
        label="zh_wikisource",
        chunk_long=True,
    )


def prepare_zh_wiki(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    clean = V1._load_clean_zh()

    def accept(text: str) -> bool:
        text = V1._zh_to_simplified(text)
        return clean.classify(text, min_chars=min_chars, min_cjk=40) == "keep"

    print("   下载 wikimedia/wikipedia 20231101.zh（对 v1+v2 中文维基去重）", flush=True)
    return _write_docs(
        out_path,
        (
            V1._zh_to_simplified(doc)
            for doc in _iter_hf_files(
                "wikimedia/wikipedia",
                "20231101.zh",
                "train",
                "text",
                label="zh_wiki",
            )
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=accept,
        label="zh_wiki",
    )


def prepare_zh_cosmopedia(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    clean = V1._load_clean_zh()

    def accept(text: str) -> bool:
        text = V1._zh_to_simplified(text)
        return clean.classify(text, min_chars=min_chars, min_cjk=40) == "keep"

    print(
        "   下载 opencsg/chinese-cosmopedia（优先教科书 / WikiHow，排除幼儿故事）",
        flush=True,
    )
    return _write_docs(
        out_path,
        (
            V1._zh_to_simplified(doc)
            for doc in _iter_hf_files(
                "opencsg/chinese-cosmopedia",
                None,
                "train",
                "text",
                extra_ok=_cosmo_ok,
                label="zh_cosmopedia",
            )
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=accept,
        label="zh_cosmopedia",
        chunk_long=True,
    )


def prepare_zh_fineweb(
    out_path: Path, budget: int, seen: set, min_chars: int, min_score: float
) -> dict:
    clean = V1._load_clean_zh()

    def accept(text: str) -> bool:
        text = V1._zh_to_simplified(text)
        return clean.classify(text, min_chars=min_chars, min_cjk=40) == "keep"

    print(f"   下载 opencsg/chinese-fineweb-edu-v2 (score>={min_score}) 剩余", flush=True)
    return _write_docs(
        out_path,
        (
            V1._zh_to_simplified(doc)
            for doc in _iter_hf_files(
                "opencsg/chinese-fineweb-edu-v2",
                None,
                "train",
                "text",
                score_field="score",
                min_score=min_score,
                label="zh_fineweb_edu",
            )
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=accept,
        label="zh_fineweb_edu",
    )


def prepare_en_wiki(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   下载 wikimedia/wikipedia 20231101.en 剩余", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_files(
            "wikimedia/wikipedia", "20231101.en", "train", "text", label="en_wiki"
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_english(t, min_chars),
        label="en_wiki",
    )


def prepare_en_gutenberg(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    last_err = ""
    candidates = [
        ("common-pile/project_gutenberg_filtered", None, "train", "text"),
        ("deepmind/pg19", None, "train", "text"),
    ]
    for hf_id, config, split, field in candidates:
        print(f"   尝试英文公版书 {hf_id}", flush=True)
        try:
            st = _write_docs(
                out_path,
                _iter_hf_files(
                    hf_id,
                    config,
                    split,
                    field,
                    label="en_gutenberg",
                    prefer_stream=(hf_id.startswith("deepmind/")),
                ),
                budget,
                seen=seen,
                min_chars=min_chars,
                accept=lambda t: V1._looks_english(t, min_chars),
                label="en_gutenberg",
                chunk_long=True,
            )
        except Exception as e:
            last_err = f"{hf_id}: {type(e).__name__}: {e}"
            print(f"   [跳过] {last_err}", flush=True)
            continue
        if st.get("docs_kept", 0) == 0 and st.get("bytes", 0) == 0:
            last_err = f"{hf_id}: 0 docs"
            if out_path.exists():
                out_path.unlink()
            continue
        st["hf_id"] = hf_id
        return st
    return {
        "path": rel(out_path),
        "status": "error",
        "error": last_err or "no gutenberg source",
        "bytes": 0,
        "docs_kept": 0,
    }


def prepare_en_qa(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    last_err = ""
    candidates = [
        ("HuggingFaceTB/cosmopedia", "wikihow", "train", "text", None),
        ("HuggingFaceTB/cosmopedia", "openstax", "train", "text", None),
        ("HuggingFaceTB/cosmopedia", "khanacademy", "train", "text", None),
        ("HuggingFaceH4/stack-exchange-preferences", None, "train", "text", _qa_text),
    ]
    # 多源顺序追加到同一 part，直到满预算
    merged_err = []
    any_ok = False
    for hf_id, config, split, field, builder in candidates:
        remain = budget
        if out_path.is_file():
            remain = max(0, budget - out_path.stat().st_size)
        if remain <= 0:
            break
        print(f"   尝试英文问答/教科书 {hf_id}" + (f"/{config}" if config else ""), flush=True)
        try:
            st = _write_docs(
                out_path,
                _iter_hf_files(
                    hf_id,
                    config,
                    split,
                    field,
                    text_builder=builder,
                    label=f"en_qa:{config or hf_id.split('/')[-1]}",
                ),
                budget,
                seen=seen,
                min_chars=min_chars,
                accept=lambda t: V1._looks_english(t, min_chars),
                label="en_qa",
                chunk_long=True,
            )
        except Exception as e:
            last_err = f"{hf_id}/{config}: {type(e).__name__}: {e}"
            print(f"   [跳过] {last_err}", flush=True)
            merged_err.append(last_err)
            continue
        any_ok = True
        if st.get("bytes", 0) >= int(budget * 0.98):
            st["sources_error"] = merged_err
            return st
    if any_ok and out_path.is_file() and out_path.stat().st_size > 0:
        return {
            "path": rel(out_path),
            "bytes": out_path.stat().st_size,
            "status": "ok",
            "sources_error": merged_err,
            "note": "部分英文问答源失败，已用成功源尽量凑额度",
        }
    return {
        "path": rel(out_path),
        "status": "error",
        "error": last_err or "no en_qa source",
        "bytes": 0,
        "docs_kept": 0,
        "sources_error": merged_err,
    }


def prepare_en_fineweb(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   下载 HuggingFaceFW/fineweb-edu sample-10BT 剩余（封顶）", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_files(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            "train",
            "text",
            label="en_fineweb_edu",
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_english(t, min_chars),
        label="en_fineweb_edu",
    )


def prepare_ja_wiki(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   下载 wikimedia/wikipedia 20231101.ja 剩余", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_files(
            "wikimedia/wikipedia", "20231101.ja", "train", "text", label="ja_wiki"
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_japanese(t, min_chars),
        label="ja_wiki",
    )


def prepare_ja_aozora(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    last_err = ""
    candidates = [
        ("globis-university/aozorabunko-clean", None, "train", "text"),
        ("Podtech/llm-jp-corpus-v4-ja_aozorabunko", None, "train", "text"),
    ]
    for hf_id, config, split, field in candidates:
        print(f"   尝试青空文库剩余 {hf_id}", flush=True)
        try:
            st = _write_docs(
                out_path,
                _iter_hf_files(
                    hf_id,
                    config,
                    split,
                    field,
                    extra_ok=V1._aozora_ok,
                    label="ja_aozora",
                ),
                budget,
                seen=seen,
                min_chars=min_chars,
                accept=lambda t: V1._looks_japanese(t, min_chars),
                label="ja_aozora",
                chunk_long=True,
            )
        except Exception as e:
            last_err = f"{hf_id}: {type(e).__name__}: {e}"
            print(f"   [跳过] {last_err}", flush=True)
            continue
        st["hf_id"] = hf_id
        return st
    return {
        "path": rel(out_path),
        "status": "skipped",
        "error": last_err or "no aozora leftover",
        "bytes": 0,
        "docs_kept": 0,
    }


def prepare_ja_llmjp(out_path: Path, budget: int, seen: set, min_chars: int, cache_dir: Path) -> dict:
    notes = []
    official_ok = False

    def official_docs():
        nonlocal official_ok
        n = 0
        for doc in _iter_llmjp_official(cache_dir, "ja_llmjp"):
            official_ok = True
            n += 1
            yield doc
        if n == 0:
            raise RuntimeError("GitLab official yielded 0 docs")

    print("   优先从官方 GitLab 采集 llm-jp-corpus-v4 的 kaken / kokkai / e-gov", flush=True)
    try:
        st = _write_docs(
            out_path,
            official_docs(),
            budget,
            seen=seen,
            min_chars=min_chars,
            accept=lambda t: V1._looks_japanese(t, min_chars),
            label="ja_llmjp",
            chunk_long=True,
        )
        if st.get("bytes", 0) >= int(budget * 0.98):
            st["source"] = "gitlab.llm-jp.nii.ac.jp"
            return st
        notes.append("GitLab 官方源未凑满额度，继续用 Podtech HF 转存补足")
        print(f"   {notes[-1]}", flush=True)
    except Exception as e:
        notes.append(f"GitLab official failed: {type(e).__name__}: {e}")
        print(f"   {notes[-1]}，回退 Podtech HF 转存", flush=True)

    hf_ids = [
        "Podtech/llm-jp-corpus-v4-ja_kaken",
        "Podtech/llm-jp-corpus-v4-ja_kokkai_giji",
        "Podtech/llm-jp-corpus-v4-ja_e-gov",
    ]

    def hf_docs():
        for hf_id in hf_ids:
            print(f"   回退下载 {hf_id}", flush=True)
            yield from _iter_hf_files(hf_id, None, "train", "text", label=hf_id)
            time.sleep(SHARD_SLEEP_SEC)

    try:
        st = _write_docs(
            out_path,
            hf_docs(),
            budget,
            seen=seen,
            min_chars=min_chars,
            accept=lambda t: V1._looks_japanese(t, min_chars),
            label="ja_llmjp",
            chunk_long=True,
        )
        st["source"] = "Podtech HF fallback"
        st["notes"] = notes
        return st
    except Exception as e:
        return {
            "path": rel(out_path),
            "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "bytes": out_path.stat().st_size if out_path.exists() else 0,
            "notes": notes,
        }


def prepare_ja_fineweb(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   下载 hotchpotch/fineweb-2-edu-japanese sample_10BT 剩余 (score>=2.6)", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_files(
            "hotchpotch/fineweb-2-edu-japanese",
            "sample_10BT",
            "train",
            "text",
            score_field="score",
            min_score=2.6,
            label="ja_fineweb_edu",
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_japanese(t, min_chars),
        label="ja_fineweb_edu",
    )


def _write_manifest(path: Path, meta: dict) -> None:
    _assert_safe_path(path, kind="write")
    tmp = path.with_suffix(path.suffix + ".tmp")
    _assert_safe_path(tmp, kind="write")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _self_test_stop() -> int:
    """不访问正式语料、不联网。验证写满预算后生产者不再继续“下载”分片，
    以及已写满的 .partial 续跑时会被直接 finalize。"""
    out_dir = ROOT / "data" / "spm_corpus_v3_smoke" / "stop_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    def _cleanup(path: Path) -> None:
        for p in (path, _partial_path(path)):
            if p.is_file():
                p.unlink()

    # --- test 1: stop producer after budget ---
    out1 = out_dir / "fake_stop.txt"
    _cleanup(out1)
    downloads: list[int] = []
    budget1 = 4000

    def producer():
        for shard in range(1, 21):
            if _active_stop() and _active_stop()():
                print(f"   stop_test: 生产者在分片 {shard} 前停止", flush=True)
                return
            downloads.append(shard)
            print(f"   stop_test: fake download shard {shard}/20", flush=True)
            for i in range(80):
                if _active_stop() and _active_stop()():
                    return
                yield ("测试文档内容" * 5 + f" s{shard}-{i}")

    st = _write_docs(
        out1,
        producer(),
        budget1,
        seen=set(),
        min_chars=20,
        label="stop_test",
        resume=False,
    )
    if st.get("status") != "ok":
        failures.append(f"test1 status={st}")
    size1 = out1.stat().st_size if out1.exists() else 0
    # 小预算下 remaining<64KiB 的提前结束是预期行为；生产预算以 GB 计，98% 判定仍然有效。
    if size1 > budget1 or size1 < int(budget1 * 0.90):
        failures.append(f"test1 size out of range: {size1}/{budget1}")
    if not downloads:
        failures.append("test1 producer never started")
    elif max(downloads) > 2:
        failures.append(f"test1 downloaded too many shards: {downloads}")
    print(
        f"self-test 1: bytes={st.get('bytes')} shards={downloads} status={st.get('status')}",
        flush=True,
    )

    # --- test 2: complete partial is finalized, producer not started ---
    out2 = out_dir / "fake_resume.txt"
    _cleanup(out2)
    tmp2 = _partial_path(out2)
    budget2 = 8000
    payload = "续跑测试文档ABCDEFG" * 8 + "\n\n"
    n = 0
    with tmp2.open("w", encoding="utf-8") as f:
        while n < int(budget2 * 0.99):
            f.write(payload)
            n += len(payload.encode("utf-8"))
    downloads2: list[int] = []

    def producer2():
        for shard in range(1, 10):
            downloads2.append(shard)
            yield "这不该被读取的文档内容 " * 20

    st2 = _write_docs(
        out2,
        producer2(),
        budget2,
        seen=set(),
        min_chars=20,
        label="resume_test",
        resume=True,
    )
    if st2.get("status") != "ok":
        failures.append(f"test2 status={st2}")
    if not out2.is_file() or not _part_complete(out2, budget2):
        failures.append("test2 did not finalize partial to txt")
    if tmp2.is_file():
        failures.append("test2 leftover partial after finalize")
    if downloads2:
        failures.append(f"test2 producer ran despite complete partial: {downloads2}")
    print(
        f"self-test 2: bytes={st2.get('bytes')} shards={downloads2} note={st2.get('note')}",
        flush=True,
    )

    if failures:
        print("self-test FAILED:", "; ".join(failures), file=sys.stderr, flush=True)
        return 1
    print("self-test stop: OK", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="准备 data/spm_corpus_v3 高质量中英日语料（对 v1+v2 去重，不覆盖现有文件）"
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--v1-dir", type=Path, default=DEFAULT_V1)
    p.add_argument("--v2-dir", type=Path, default=DEFAULT_V2)
    p.add_argument("--min-chars", type=int, default=80)
    p.add_argument("--zh-min-score", type=float, default=0.80)
    p.add_argument("--smoke", action="store_true", help="冒烟：按 1/200 预算试通各源")
    p.add_argument("--force", action="store_true", help="忽略已有 parts，重新采集")
    p.add_argument("--only", default="", help="只跑这些 part key，逗号分隔")
    p.add_argument(
        "--skip-prior-dedup",
        action="store_true",
        help="调试用：不装入 v1/v2 文档 hash（正式采集不要开）",
    )
    p.add_argument(
        "--self-test-stop",
        action="store_true",
        help="本地小测试：写满预算后生产者必须停止；不碰正式 parts",
    )
    args = p.parse_args()
    if args.self_test_stop:
        return _self_test_stop()

    frac = 1 / 200 if args.smoke else 1.0
    budgets = _scale(BUDGETS, frac)
    targets = _scale(TARGETS, frac)
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.smoke and args.out_dir == DEFAULT_OUT:
        out_dir = SMOKE_OUT
    out_dir = _assert_safe_out_dir(out_dir)

    v1_dir = args.v1_dir if args.v1_dir.is_absolute() else ROOT / args.v1_dir
    v2_dir = args.v2_dir if args.v2_dir.is_absolute() else ROOT / args.v2_dir
    if not v1_dir.is_dir() and not args.skip_prior_dedup:
        print(f"[错误] 找不到 v1 语料目录: {rel(v1_dir)}", file=sys.stderr)
        return 1
    if not v2_dir.is_dir() and not args.skip_prior_dedup:
        print(f"[错误] 找不到 v2 语料目录: {rel(v2_dir)}", file=sys.stderr)
        return 1

    parts_dir = out_dir / "parts"
    cache_dir = out_dir / "cache"
    parts_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _assert_safe_path(parts_dir, kind="write")
    _assert_safe_path(cache_dir, kind="write")

    print("=== prepare_spm_corpus_v3 ===", flush=True)
    print(f"out_dir={rel(out_dir)}", flush=True)
    print(f"v1_dir={rel(v1_dir)}  v2_dir={rel(v2_dir)}", flush=True)
    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(default hub)')}", flush=True)
    print(
        f"https_proxy={os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY') or '(none)'}",
        flush=True,
    )
    print(f"smoke={args.smoke} force={args.force}", flush=True)
    print(
        "目标新文本: "
        + ", ".join(f"{k}={v:,} bytes ({v / GIB:.3f} GiB)" for k, v in targets.items()),
        flush=True,
    )
    print(
        "未采用: Books-zh（版权风险）、CCI3-HQ（需协议且与 FineWeb-Edu 中文重叠）、"
        "SkyPile、百度百科/知乎原始抓取",
        flush=True,
    )

    wanted = [x.strip() for x in args.only.split(",") if x.strip()]
    jobs = [
        ("zh_stories", lambda path, bud, seen: prepare_zh_stories(path, bud, seen, args.min_chars)),
        ("zh_wikisource", lambda path, bud, seen: prepare_zh_wikisource(path, bud, seen, args.min_chars)),
        ("zh_wiki", lambda path, bud, seen: prepare_zh_wiki(path, bud, seen, args.min_chars)),
        ("zh_cosmopedia", lambda path, bud, seen: prepare_zh_cosmopedia(path, bud, seen, args.min_chars)),
        ("en_wiki", lambda path, bud, seen: prepare_en_wiki(path, bud, seen, args.min_chars)),
        ("en_gutenberg", lambda path, bud, seen: prepare_en_gutenberg(path, bud, seen, args.min_chars)),
        ("en_qa", lambda path, bud, seen: prepare_en_qa(path, bud, seen, args.min_chars)),
        ("ja_aozora", lambda path, bud, seen: prepare_ja_aozora(path, bud, seen, args.min_chars)),
        ("ja_wiki", lambda path, bud, seen: prepare_ja_wiki(path, bud, seen, args.min_chars)),
        (
            "ja_llmjp",
            lambda path, bud, seen: prepare_ja_llmjp(path, bud, seen, args.min_chars, cache_dir),
        ),
        (
            "zh_fineweb_edu",
            lambda path, bud, seen: prepare_zh_fineweb(
                path, bud, seen, args.min_chars, args.zh_min_score
            ),
        ),
        ("en_fineweb_edu", lambda path, bud, seen: prepare_en_fineweb(path, bud, seen, args.min_chars)),
        ("ja_fineweb_edu", lambda path, bud, seen: prepare_ja_fineweb(path, bud, seen, args.min_chars)),
    ]
    if wanted:
        jobs = [j for j in jobs if j[0] in wanted]
        missing = set(wanted) - {j[0] for j in jobs}
        if missing:
            print(f"[错误] 未知 --only key: {', '.join(sorted(missing))}", file=sys.stderr)
            return 1

    seen_by_lang: dict[str, set] = {"zh": set(), "en": set(), "ja": set()}
    prior_hash_stats: dict[str, dict] = {}
    prior_loaded: set[str] = set()
    stats: dict[str, dict] = {}
    fallbacks: list[dict] = []
    t0 = time.perf_counter()
    errors: list[str] = []

    def ensure_prior_seen(lang: str) -> None:
        if args.skip_prior_dedup or lang in prior_loaded:
            return
        prior_hash_stats[lang] = {}
        for label, src_dir in (("v1", v1_dir), ("v2", v2_dir)):
            src = src_dir / f"{lang}.txt"
            print(f"   装入 {label} {lang} 文档 hash: {rel(src)}", flush=True)
            prior_hash_stats[lang][label] = V2._load_hashes(src, seen_by_lang[lang])
            info = prior_hash_stats[lang][label]
            print(
                f"   {label} {lang}: {info['docs']:,} 篇, {info['bytes']:,} bytes, {info['seconds']}s",
                flush=True,
            )
        prior_loaded.add(lang)

    def lang_bytes(lang: str) -> int:
        total = 0
        for k, st in stats.items():
            if k.startswith(lang + "_") and st.get("status") in {
                "ok",
                "skipped_existing",
                "skipped",
            }:
                total += int(st.get("bytes") or 0)
        return total

    def fill_budget(key: str, default: int) -> int:
        lang = key.split("_", 1)[0]
        remain = max(0, targets[lang] - lang_bytes(lang))
        if key in FILLER_KEYS:
            return remain
        return min(default, remain)

    def dump_manifest(assembled: Optional[dict] = None, final: bool = False) -> None:
        meta = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "out_dir": rel(out_dir),
            "v1_dir": rel(v1_dir),
            "v2_dir": rel(v2_dir),
            "final_train_token_targets": FINAL_TRAIN_TARGETS,
            "existing_train_tokens": EXISTING_TRAIN,
            "new_train_token_targets": NEW_TRAIN_TOKENS,
            "tok_per_byte": TOK_PER_BYTE,
            "targets_bytes": targets,
            "unit": "UTF-8 bytes, 1 GiB = 1073741824",
            "smoke": bool(args.smoke),
            "hf_endpoint": os.environ.get("HF_ENDPOINT", ""),
            "https_proxy": os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "",
            "zh_min_score": args.zh_min_score,
            "min_chars": args.min_chars,
            "prior_hashes": prior_hash_stats,
            "skip_prior_dedup": bool(args.skip_prior_dedup),
            "excluded_sources": [
                "Geralt-Targaryen/Books-zh",
                "BAAI/CCI3-HQ",
                "data/seed_v2_zh_hq_v2/skypile_zh.txt",
                "data/seed_v2_zh_hq_v2/skypile_zh_more.txt",
                "data/seed_v2_zh_hq_v2/web_zh_clean_base.txt",
                "data/seed_v2_zh_hq_v2/wiki_zh_clean_base.txt",
                "raw Baidu Baike / Zhihu crawls",
            ],
            "budgets": budgets,
            "parts": stats,
            "fallbacks": fallbacks,
            "assembled": assembled or {},
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
            "note": "v3 新文本，已对 v1+v2 文档去重；未覆盖 v1/v2 或现用编码 bin。",
            "complete": bool(final),
        }
        _write_manifest(out_dir / "manifest.json", meta)

    def run_one(key: str, fn, budget: int) -> dict:
        lang = key.split("_", 1)[0]
        ensure_prior_seen(lang)
        path = parts_dir / f"{key}.txt"
        if budget <= 0:
            print(f"→ {key}: 预算已满，跳过", flush=True)
            st = {"path": rel(path), "bytes": path.stat().st_size if path.is_file() else 0, "status": "skipped_budget"}
            stats[key] = st
            dump_manifest()
            return st
        print(f"→ {key} budget={budget:,} bytes → {rel(path)}", flush=True)
        if not args.force:
            finalized = _finalize_complete_part(path, budget)
            if finalized:
                print(
                    f"   已有 {path.stat().st_size:,} bytes（来自 {finalized['from']}），"
                    f"达到预算，跳过下载",
                    flush=True,
                )
                for doc in V1._iter_local_docs(path):
                    V2._add_seen(doc, seen_by_lang[lang])
                prev = stats.get(key) or {}
                st = {
                    "path": rel(path),
                    "bytes": path.stat().st_size,
                    "status": "ok" if finalized["from"] == "partial" else "skipped_existing",
                    "note": (
                        "finalized from .partial (>=98% budget); no re-download"
                        if finalized["from"] == "partial"
                        else "existing part already complete; no re-download"
                    ),
                }
                if prev.get("status") == "error":
                    st["previous_error"] = prev.get("error")
                    st["note"] += "（此前 manifest 为 error，但已写满，按完成处理）"
                stats[key] = st
                dump_manifest()
                return st
        if args.force:
            for leftover in (path, _partial_path(path)):
                if leftover.is_file():
                    leftover.unlink()
        try:
            st = fn(path, budget, seen_by_lang[lang])
        except Exception as e:
            finalized = _finalize_complete_part(path, budget)
            if finalized:
                st = {
                    "path": rel(path),
                    "bytes": path.stat().st_size,
                    "status": "ok",
                    "note": "partial already met budget; later download error ignored after finalize",
                    "error_ignored": f"{type(e).__name__}: {e}",
                }
                print(
                    f"   {key}: 下载或扫描报错，但已写满预算，按完成处理: {st['error_ignored']}",
                    flush=True,
                )
            else:
                st = {
                    "path": rel(path),
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "bytes": path.stat().st_size if path.exists() else 0,
                }
                print(f"   [错误] {key}: {st['error']}", file=sys.stderr, flush=True)
        stats[key] = st
        if st.get("status") == "error":
            errors.append(key)
        dump_manifest()
        return st

    job_fn = {k: fn for k, fn in jobs}
    for key, fn in jobs:
        run_one(key, fn, fill_budget(key, budgets[key]))

    # 短收后按高质量顺序补量
    if not wanted:
        for lang, order in FALLBACK_ORDER.items():
            short = targets[lang] - lang_bytes(lang)
            if short <= max(8 * MIB, int(targets[lang] * 0.02)):
                continue
            print(
                f"→ {lang} 尚缺 {short:,} bytes ({short / GIB:.3f} GiB)，尝试补足",
                flush=True,
            )
            for key in order:
                short = targets[lang] - lang_bytes(lang)
                if short <= max(8 * MIB, int(targets[lang] * 0.02)):
                    break
                if key not in job_fn:
                    continue
                path = parts_dir / f"{key}.txt"
                already = path.stat().st_size if path.is_file() else 0
                # 给该源追加额度
                new_budget = already + short
                prev = stats.get(key, {})
                if prev.get("status") == "error" and already == 0:
                    # 重试失败源
                    errors[:] = [e for e in errors if e != key]
                print(
                    f"   补量 {key}: 已有 {already:,}，目标 {new_budget:,}",
                    flush=True,
                )
                fallbacks.append(
                    {
                        "lang": lang,
                        "key": key,
                        "added_budget": short,
                        "reason": f"{lang} shortfall after first pass",
                    }
                )
                # 让续跑从已有文件继续
                run_one(key, job_fn[key], new_budget)

    assembled: dict[str, dict] = {}
    for lang, keys in ASSEMBLIES.items():
        if wanted and not any(k in wanted for k in keys):
            continue
        paths = [parts_dir / f"{k}.txt" for k in keys]
        dest = out_dir / f"{lang}.txt"
        assembled[lang] = V2._concat(paths, dest)
        # V2._concat 用 V2 的安全检查；dest 在 v3 下，V2 保护列表不含 v3，可通过。
        # 再确认没有写到受保护路径。
        _assert_safe_path(dest, kind="write")
        print(
            f"   组装 {lang}.txt: {assembled[lang]['bytes']:,} bytes "
            f"({assembled[lang]['bytes'] / GIB:.3f} GiB)",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    dump_manifest(assembled=assembled, final=True)
    print("=== 汇总 ===", flush=True)
    short_langs = []
    for lang, info in assembled.items():
        tgt = targets.get(lang, 0)
        ratio = info["bytes"] / tgt if tgt else 1.0
        print(
            f"{lang}: {info['bytes']:,} bytes ({info['bytes'] / GIB:.3f} GiB) "
            f"目标 {tgt / GIB:.3f} GiB ({100 * ratio:.1f}%) → {info['path']}",
            flush=True,
        )
        if tgt and ratio < 0.90:
            short_langs.append(lang)
    print(f"manifest: {rel(out_dir / 'manifest.json')}", flush=True)
    print(f"elapsed: {elapsed}s", flush=True)
    if errors:
        print("失败的源: " + ", ".join(errors), file=sys.stderr, flush=True)
    if short_langs:
        print("未达 90% 额度的语言: " + ", ".join(short_langs), file=sys.stderr, flush=True)
        return 2
    if errors:
        # 有源失败但语言额度已够，仍视为可继续编码
        return 0
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code or 0))
