#!/usr/bin/env python3
"""准备 spm_corpus_v2：在 v1 之外再采集一批高质量中英日语料。

只写 data/spm_corpus_v2/（或冒烟目录 data/spm_corpus_v2_smoke/），
不改写 v1 文本 / 现用编码 bin，不碰词表与 checkpoints。
开始前把 data/spm_corpus_v1 的文档 hash 装入 seen，流式源从头读时自动跳过已采文档。
parts 与 .partial 支持中断续跑。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
MIB = 1024**2

DEFAULT_OUT = ROOT / "data" / "spm_corpus_v2"
DEFAULT_V1 = ROOT / "data" / "spm_corpus_v1"
SMOKE_OUT = ROOT / "data" / "spm_corpus_v2_smoke"
STORIES_ZH = ROOT / "data" / "seed_v2_zh_hq_v2" / "stories_zh.txt"

# 仅 v2 新文本的目标字节（不含 v1）。按 tok/byte 估算，合并后训练集约 1.5B。
# 新增 token 大致 50% zh / 25% en / 25% ja。
TARGETS = {
    "zh": int(2.12 * GIB),  # ≈ 2.12 GiB
    "en": int(1.09 * GIB),  # ≈ 1.09 GiB
    "ja": int(1.37 * GIB),  # ≈ 1.37 GiB
}

# 各 part 的优先预算；FineWeb 与 aozora 在运行时按该语言剩余额度补足。
BUDGETS = {
    "zh_stories": 64 * MIB,  # 本地故事，小量且去重
    "zh_fineweb_edu": TARGETS["zh"],
    "en_wiki": 300 * MIB,
    "en_fineweb_edu": TARGETS["en"],
    "ja_wiki": 300 * MIB,
    "ja_aozora": 200 * MIB,  # 尽量收完青空剩余，不够由 FineWeb 补
    "ja_fineweb_edu": TARGETS["ja"],
}

FILLER_KEYS = {"zh_fineweb_edu", "en_fineweb_edu", "ja_fineweb_edu"}
ASSEMBLIES = {
    "zh": ["zh_stories", "zh_fineweb_edu"],
    "en": ["en_wiki", "en_fineweb_edu"],
    "ja": ["ja_wiki", "ja_aozora", "ja_fineweb_edu"],
}
CORE_KEYS = {
    "zh": ["zh_fineweb_edu"],
    "en": ["en_wiki", "en_fineweb_edu"],
    "ja": ["ja_wiki", "ja_fineweb_edu"],
}

PROTECTED_PREFIXES = (
    "data/spm_v1_50k_unigram_train.bin",
    "data/spm_v1_50k_unigram_val.bin",
    "data/spm_v1_50k_unigram_smoke_train.bin",
    "data/spm_v1_50k_unigram_smoke_val.bin",
    "data/spm_corpus_v1/",
    "data/spm_corpus_v1",
    "data/spm_vocabs_v1/",
    "data/spm_vocabs_v1",
    "checkpoints/",
    "checkpoints",
    "data/seed_v2_zh_hq_v2_train.bin",
    "data/seed_v2_zh_hq_v2_val.bin",
)


def rel(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _load_v1_mod():
    path = ROOT / "scripts" / "prepare_spm_corpus_v1.py"
    spec = importlib.util.spec_from_file_location("prepare_spm_corpus_v1", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


V1 = _load_v1_mod()


# 已知数据集的 parquet 目录。按分片下载并缓存后本地读取，避免流式连接中断后从头重拉。
PARQUET_PREFIX = {
    ("opencsg/chinese-fineweb-edu-v2", None): "data",
    ("HuggingFaceFW/fineweb-edu", "sample-10BT"): "sample/10BT",
    ("hotchpotch/fineweb-2-edu-japanese", "sample_10BT"): "sample_10BT",
    ("wikimedia/wikipedia", "20231101.en"): "20231101.en",
    ("wikimedia/wikipedia", "20231101.ja"): "20231101.ja",
}


def _list_parquet_paths(hf_id: str, prefix: str) -> list[str]:
    from huggingface_hub import list_repo_tree

    paths: list[str] = []
    for item in list_repo_tree(
        hf_id, path_in_repo=prefix, repo_type="dataset", recursive=True
    ):
        path = getattr(item, "path", "") or ""
        if not path.endswith(".parquet"):
            continue
        name = path.rsplit("/", 1)[-1]
        if name.startswith("test-"):
            continue
        paths.append(path)
    paths.sort()
    return paths


def _iter_parquet_texts(
    local: Path,
    text_field: str,
    *,
    score_field: Optional[str] = None,
    min_score: Optional[float] = None,
    extra_ok: Optional[Callable[[dict], bool]] = None,
):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(local))
    wanted = [text_field]
    if score_field and score_field in pf.schema.names:
        wanted.append(score_field)
    if extra_ok is not None:
        wanted = list(pf.schema.names)
    # 只读需要的列，按 row group 迭代，避免整片进内存
    have = [c for c in wanted if c in pf.schema.names]
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i, columns=have)
        for ex in table.to_pylist():
            if extra_ok is not None and not extra_ok(ex):
                continue
            if score_field and min_score is not None:
                try:
                    score = float(ex.get(score_field))
                except (TypeError, ValueError):
                    continue
                if score < min_score:
                    continue
            raw = ex.get(text_field) or ""
            if isinstance(raw, str) and raw.strip():
                yield raw


def _iter_hf_parquets(
    hf_id: str,
    prefix: str,
    text_field: str,
    *,
    score_field: Optional[str] = None,
    min_score: Optional[float] = None,
    extra_ok: Optional[Callable[[dict], bool]] = None,
    label: str = "",
):
    from huggingface_hub import hf_hub_download

    paths = _list_parquet_paths(hf_id, prefix)
    if not paths:
        raise RuntimeError(f"no parquet files under {hf_id}:{prefix}")
    print(f"   {label}: 共 {len(paths)} 个 parquet 分片，将逐片下载后本地读取", flush=True)
    total = 0
    last = time.perf_counter()
    for i, rel_path in enumerate(paths, 1):
        print(
            f"   {label}: 准备分片 {i}/{len(paths)} {rel_path}",
            flush=True,
        )
        local = hf_hub_download(
            repo_id=hf_id,
            filename=rel_path,
            repo_type="dataset",
            resume_download=True,
        )
        size = Path(local).stat().st_size
        print(
            f"   {label}: 读取 {rel_path} ({size / MIB:.1f} MiB)",
            flush=True,
        )
        n_shard = 0
        for raw in _iter_parquet_texts(
            Path(local),
            text_field,
            score_field=score_field,
            min_score=min_score,
            extra_ok=extra_ok,
        ):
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
        print(
            f"   {label}: 分片 {rel_path} 完成，本片 {n_shard:,} 篇，累计 {total:,}",
            flush=True,
        )


def _iter_hf_logged(
    hf_id: str,
    config: Optional[str],
    split: str,
    text_field: str,
    *,
    score_field: Optional[str] = None,
    min_score: Optional[float] = None,
    extra_ok: Optional[Callable[[dict], bool]] = None,
    label: str = "",
):
    """优先按 parquet 分片下载缓存，失败则回退到 v1 的流式读取。"""
    prefix = PARQUET_PREFIX.get((hf_id, config))
    if prefix:
        try:
            yield from _iter_hf_parquets(
                hf_id,
                prefix,
                text_field,
                score_field=score_field,
                min_score=min_score,
                extra_ok=extra_ok,
                label=label,
            )
            return
        except Exception as e:
            print(
                f"   {label}: parquet 分片路径失败，回退流式: {type(e).__name__}: {e}",
                flush=True,
            )
    n = 0
    last = time.perf_counter()
    for doc in V1._iter_hf_text(
        hf_id,
        config,
        split,
        text_field,
        score_field=score_field,
        min_score=min_score,
        extra_ok=extra_ok,
    ):
        n += 1
        now = time.perf_counter()
        if n % 2000 == 0 or now - last >= 30:
            print(f"   {label}: 已通过预过滤 {n:,} 篇（含稍后去重/清洗）", flush=True)
            last = now
        yield doc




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
    name = resolved.name
    if name not in {"spm_corpus_v2", "spm_corpus_v2_smoke"}:
        # 允许自定义目录，但绝对不能是 v1 或其子目录
        if "spm_corpus_v1" in resolved.parts:
            raise SystemExit("拒绝：out-dir 不能位于 data/spm_corpus_v1")
    return resolved


def _scale_budgets(frac: float) -> dict[str, int]:
    if frac >= 0.999:
        return dict(BUDGETS)
    return {k: max(64 * 1024, int(v * frac)) for k, v in BUDGETS.items()}


def _scale_targets(frac: float) -> dict[str, int]:
    if frac >= 0.999:
        return dict(TARGETS)
    return {k: max(64 * 1024, int(v * frac)) for k, v in TARGETS.items()}


def _part_complete(path: Path, budget: int) -> bool:
    return path.is_file() and path.stat().st_size >= int(budget * 0.98)


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _add_seen(text: str, seen: set[str]) -> None:
    """记录整篇及各段落 hash。

    v1 / 已写文本按空行切分后，原先只哈希到段落；新文档若带段落，
    整篇 sha1 会对不上。把段落也纳入 seen，才能跳过这些已采文档。
    """
    seen.add(V1._doc_key(text))
    for para in _paragraphs(text):
        seen.add(V1._doc_key(para))


def _is_dup(text: str, seen: set[str]) -> bool:
    if V1._doc_key(text) in seen:
        return True
    paras = _paragraphs(text)
    if paras and all(V1._doc_key(para) in seen for para in paras):
        return True
    return False


def _load_hashes(path: Path, seen: set[str]) -> dict:
    t0 = time.perf_counter()
    n = 0
    nbytes = path.stat().st_size if path.is_file() else 0
    if not path.is_file():
        return {"path": rel(path), "docs": 0, "bytes": 0, "seconds": 0, "status": "missing"}
    for doc in V1._iter_local_docs(path):
        _add_seen(doc, seen)
        n += 1
        if n % 200_000 == 0:
            print(f"   已哈希 {rel(path)} {n:,} 篇", flush=True)
    return {
        "path": rel(path),
        "docs": n,
        "bytes": nbytes,
        "seconds": round(time.perf_counter() - t0, 1),
        "status": "ok",
    }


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
) -> dict:
    """可续跑写入：优先接着 .partial，达到预算后替换为最终文件。"""
    _assert_safe_path(out_path, kind="write")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    _assert_safe_path(tmp, kind="write")

    started = time.perf_counter()
    docs_kept = 0
    docs_seen = 0
    docs_dup = 0
    docs_drop = 0
    nbytes = 0
    resumed_from = 0

    if resume and tmp.is_file() and tmp.stat().st_size > 0:
        print(
            f"   续跑 {rel(tmp)}（已有 {tmp.stat().st_size:,} bytes）",
            flush=True,
        )
        for doc in V1._iter_local_docs(tmp):
            _add_seen(doc, seen)
            docs_kept += 1
        nbytes = tmp.stat().st_size
        resumed_from = nbytes
    elif resume and out_path.is_file() and out_path.stat().st_size > 0 and not _part_complete(
        out_path, byte_budget
    ):
        print(
            f"   续跑未完成的 {rel(out_path)}（{out_path.stat().st_size:,} bytes）",
            flush=True,
        )
        out_path.replace(tmp)
        for doc in V1._iter_local_docs(tmp):
            _add_seen(doc, seen)
            docs_kept += 1
        nbytes = tmp.stat().st_size
        resumed_from = nbytes

    if nbytes >= byte_budget and docs_kept > 0:
        if tmp.is_file():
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
        }

    mode = "a" if resumed_from > 0 else "w"
    last_print = started
    with tmp.open(mode, encoding="utf-8") as f:
        for raw in docs:
            docs_seen += 1
            text = V1._clean_text(raw)
            if len(text) < min_chars:
                docs_drop += 1
                continue
            if accept is not None and not accept(text):
                docs_drop += 1
                continue
            if _is_dup(text, seen):
                docs_dup += 1
                continue
            extra = V1._byte_len(text) + 2
            if nbytes + extra > byte_budget and docs_kept > 0:
                break
            if extra > byte_budget and docs_kept == 0:
                raw_bytes = text.encode("utf-8")[:byte_budget]
                text = raw_bytes.decode("utf-8", errors="ignore").rsplit("\n", 1)[0]
                if len(text) < min_chars:
                    break
                extra = V1._byte_len(text) + 2
            _add_seen(text, seen)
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
            if nbytes >= byte_budget:
                break
        f.flush()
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


def prepare_zh_fineweb(
    out_path: Path, budget: int, seen: set, min_chars: int, min_score: float
) -> dict:
    clean = V1._load_clean_zh()

    def accept(text: str) -> bool:
        text = V1._zh_to_simplified(text)
        return clean.classify(text, min_chars=min_chars, min_cjk=40) == "keep"

    def docs():
        for doc in _iter_hf_logged(
            "opencsg/chinese-fineweb-edu-v2",
            None,
            "train",
            "text",
            score_field="score",
            min_score=min_score,
            label="zh_fineweb_edu stream",
        ):
            yield V1._zh_to_simplified(doc)

    print(
        f"   流式下载 opencsg/chinese-fineweb-edu-v2 (score>={min_score})",
        flush=True,
    )
    return _write_docs(
        out_path,
        docs(),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=accept,
        label="zh_fineweb_edu",
    )


def prepare_en_wiki(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   流式下载 wikimedia/wikipedia 20231101.en", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_logged(
            "wikimedia/wikipedia", "20231101.en", "train", "text", label="en_wiki stream"
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_english(t, min_chars),
        label="en_wiki",
    )


def prepare_en_fineweb(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   流式下载 HuggingFaceFW/fineweb-edu sample-10BT", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_logged(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            "train",
            "text",
            label="en_fineweb_edu stream",
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_english(t, min_chars),
        label="en_fineweb_edu",
    )


def prepare_ja_wiki(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   流式下载 wikimedia/wikipedia 20231101.ja", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_logged(
            "wikimedia/wikipedia", "20231101.ja", "train", "text", label="ja_wiki stream"
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_japanese(t, min_chars),
        label="ja_wiki",
    )


def prepare_ja_aozora(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    candidates = [
        ("globis-university/aozorabunko-clean", None, "train", "text"),
        ("Podtech/llm-jp-corpus-v4-ja_aozorabunko", None, "train", "text"),
    ]
    last_err = ""
    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    if tmp.is_file() and tmp.stat().st_size > 0:
        # 续跑时不再切换源
        print("   续跑已有青空文库 partial，不再切换源", flush=True)
        return _write_docs(
            out_path,
            _iter_hf_logged(
                "globis-university/aozorabunko-clean",
                None,
                "train",
                "text",
                extra_ok=V1._aozora_ok,
                label="ja_aozora stream",
            ),
            budget,
            seen=seen,
            min_chars=min_chars,
            accept=lambda t: V1._looks_japanese(t, min_chars),
            label="ja_aozora",
        )
    for hf_id, config, split, field in candidates:
        print(f"   尝试青空文库 {hf_id}", flush=True)
        try:
            docs = _iter_hf_logged(
                hf_id, config, split, field, extra_ok=V1._aozora_ok, label="ja_aozora stream"
            )
            st = _write_docs(
                out_path,
                docs,
                budget,
                seen=seen,
                min_chars=min_chars,
                accept=lambda t: V1._looks_japanese(t, min_chars),
                label="ja_aozora",
            )
            st["hf_id"] = hf_id
            if st["docs_kept"] == 0:
                last_err = f"{hf_id}: 0 docs"
                if out_path.exists():
                    out_path.unlink()
                if tmp.exists():
                    tmp.unlink()
                continue
            return st
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"   [跳过] {hf_id}: {last_err}", flush=True)
            continue
    return {
        "path": rel(out_path),
        "status": "skipped",
        "error": last_err or "no aozora source",
        "bytes": 0,
        "docs_kept": 0,
    }


def prepare_ja_fineweb(out_path: Path, budget: int, seen: set, min_chars: int) -> dict:
    print("   流式下载 hotchpotch/fineweb-2-edu-japanese sample_10BT", flush=True)
    return _write_docs(
        out_path,
        _iter_hf_logged(
            "hotchpotch/fineweb-2-edu-japanese",
            "sample_10BT",
            "train",
            "text",
            score_field="score",
            min_score=2.6,
            label="ja_fineweb_edu stream",
        ),
        budget,
        seen=seen,
        min_chars=min_chars,
        accept=lambda t: V1._looks_japanese(t, min_chars),
        label="ja_fineweb_edu",
    )


def _concat(parts: list[Path], dest: Path) -> dict:
    _assert_safe_path(dest, kind="write")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    _assert_safe_path(tmp, kind="write")
    used = []
    with tmp.open("wb") as out:
        for p in parts:
            if not p.is_file() or p.stat().st_size == 0:
                continue
            with p.open("rb") as inp:
                while True:
                    chunk = inp.read(8 * MIB)
                    if not chunk:
                        break
                    out.write(chunk)
                if p.stat().st_size > 0:
                    # 确认以换行结束，避免跨 part 粘连
                    pass
            used.append(rel(p))
    # 保证文件以换行结尾（各 part 本身已用 \n\n 分隔文档）
    tmp.replace(dest)
    return {
        "path": rel(dest),
        "bytes": dest.stat().st_size,
        "parts": used,
    }


def _write_manifest(path: Path, meta: dict) -> None:
    _assert_safe_path(path, kind="write")
    tmp = path.with_suffix(path.suffix + ".tmp")
    _assert_safe_path(tmp, kind="write")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    p = argparse.ArgumentParser(
        description="准备 data/spm_corpus_v2 高质量中英日语料（对 v1 去重，不覆盖 v1）"
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--v1-dir", type=Path, default=DEFAULT_V1)
    p.add_argument("--min-chars", type=int, default=80)
    p.add_argument(
        "--zh-min-score",
        type=float,
        default=0.80,
        help="中文 Fineweb-Edu V2 的 score 下限（默认 0.80）",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="冒烟：按 1/200 预算试通各源",
    )
    p.add_argument("--force", action="store_true", help="忽略已有 parts，重新采集")
    p.add_argument(
        "--only",
        default="",
        help="只跑这些 part key，逗号分隔，如 zh_stories,en_wiki",
    )
    p.add_argument(
        "--skip-v1-dedup",
        action="store_true",
        help="调试用：不装入 v1 文档 hash（正式采集不要开）",
    )
    args = p.parse_args()

    frac = 1 / 200 if args.smoke else 1.0
    budgets = _scale_budgets(frac)
    targets = _scale_targets(frac)
    out_dir = args.out_dir
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if args.smoke and args.out_dir == DEFAULT_OUT:
        out_dir = SMOKE_OUT
    out_dir = _assert_safe_out_dir(out_dir)

    v1_dir = args.v1_dir if args.v1_dir.is_absolute() else ROOT / args.v1_dir
    if not v1_dir.is_dir() and not args.skip_v1_dedup:
        print(f"[错误] 找不到 v1 语料目录: {rel(v1_dir)}", file=sys.stderr)
        return 1

    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    _assert_safe_path(parts_dir, kind="write")

    print("=== prepare_spm_corpus_v2 ===", flush=True)
    print(f"out_dir={rel(out_dir)}", flush=True)
    print(f"v1_dir={rel(v1_dir)}", flush=True)
    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(default hub)')}", flush=True)
    print(f"smoke={args.smoke} force={args.force}", flush=True)
    print(
        "目标新文本: "
        + ", ".join(f"{k}={v:,} bytes ({v / GIB:.3f} GiB)" for k, v in targets.items()),
        flush=True,
    )
    print(
        "未采用: SkyPile（质量偏低）、web_zh_clean_base.txt（杂质较多）、"
        "wiki_zh_clean_base.txt（繁体近重复）",
        flush=True,
    )

    wanted = [x.strip() for x in args.only.split(",") if x.strip()]
    jobs = [
        (
            "zh_stories",
            lambda path, bud, seen: prepare_zh_stories(path, bud, seen, args.min_chars),
        ),
        (
            "zh_fineweb_edu",
            lambda path, bud, seen: prepare_zh_fineweb(
                path, bud, seen, args.min_chars, args.zh_min_score
            ),
        ),
        ("en_wiki", lambda path, bud, seen: prepare_en_wiki(path, bud, seen, args.min_chars)),
        (
            "en_fineweb_edu",
            lambda path, bud, seen: prepare_en_fineweb(path, bud, seen, args.min_chars),
        ),
        ("ja_wiki", lambda path, bud, seen: prepare_ja_wiki(path, bud, seen, args.min_chars)),
        (
            "ja_aozora",
            lambda path, bud, seen: prepare_ja_aozora(path, bud, seen, args.min_chars),
        ),
        (
            "ja_fineweb_edu",
            lambda path, bud, seen: prepare_ja_fineweb(path, bud, seen, args.min_chars),
        ),
    ]
    if wanted:
        jobs = [j for j in jobs if j[0] in wanted]
        missing = set(wanted) - {j[0] for j in jobs}
        if missing:
            print(f"[错误] 未知 --only key: {', '.join(sorted(missing))}", file=sys.stderr)
            return 1

    seen_by_lang: dict[str, set] = {"zh": set(), "en": set(), "ja": set()}
    v1_hash_stats: dict[str, dict] = {}
    v1_loaded: set[str] = set()
    stats: dict[str, dict] = {}
    t0 = time.perf_counter()
    errors: list[str] = []

    def ensure_v1_seen(lang: str) -> None:
        if args.skip_v1_dedup or lang in v1_loaded:
            return
        src = v1_dir / f"{lang}.txt"
        print(f"   装入 v1 {lang} 文档 hash: {rel(src)}", flush=True)
        v1_hash_stats[lang] = _load_hashes(src, seen_by_lang[lang])
        v1_loaded.add(lang)
        info = v1_hash_stats[lang]
        print(
            f"   v1 {lang}: {info['docs']:,} 篇, {info['bytes']:,} bytes, {info['seconds']}s",
            flush=True,
        )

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
        if key in FILLER_KEYS or key == "ja_aozora":
            return max(0, targets[lang] - lang_bytes(lang))
        return min(default, max(0, targets[lang] - lang_bytes(lang)))

    def dump_manifest(assembled: Optional[dict] = None, final: bool = False) -> None:
        meta = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "out_dir": rel(out_dir),
            "v1_dir": rel(v1_dir),
            "targets": targets,
            "unit": "UTF-8 bytes, 1 GiB = 1073741824",
            "smoke": bool(args.smoke),
            "hf_endpoint": os.environ.get("HF_ENDPOINT", ""),
            "zh_min_score": args.zh_min_score,
            "min_chars": args.min_chars,
            "v1_hashes": v1_hash_stats,
            "skip_v1_dedup": bool(args.skip_v1_dedup),
            "excluded_sources": [
                "data/seed_v2_zh_hq_v2/skypile_zh.txt",
                "data/seed_v2_zh_hq_v2/skypile_zh_more.txt",
                "data/seed_v2_zh_hq_v2/web_zh_clean_base.txt",
                "data/seed_v2_zh_hq_v2/wiki_zh_clean_base.txt",
            ],
            "budgets": budgets,
            "parts": stats,
            "assembled": assembled or {},
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
            "note": "v2 新文本，已对 v1 文档去重；未覆盖 v1 或现用编码 bin。",
            "complete": bool(final),
        }
        _write_manifest(out_dir / "manifest.json", meta)

    for key, fn in jobs:
        lang = key.split("_", 1)[0]
        ensure_v1_seen(lang)
        budget = fill_budget(key, budgets[key])
        path = parts_dir / f"{key}.txt"
        if budget <= 0:
            print(f"→ {key}: 预算已满，跳过", flush=True)
            stats[key] = {"path": rel(path), "bytes": 0, "status": "skipped_budget"}
            dump_manifest()
            continue
        print(f"→ {key} budget={budget:,} bytes → {rel(path)}", flush=True)
        if not args.force and _part_complete(path, budget):
            print(
                f"   已有 {path.stat().st_size:,} bytes，跳过（--force 可重做）",
                flush=True,
            )
            for doc in V1._iter_local_docs(path):
                _add_seen(doc, seen_by_lang[lang])
            stats[key] = {
                "path": rel(path),
                "bytes": path.stat().st_size,
                "status": "skipped_existing",
            }
            dump_manifest()
            continue
        if args.force:
            for leftover in (path, path.with_suffix(path.suffix + ".partial")):
                if leftover.is_file():
                    leftover.unlink()
        try:
            st = fn(path, budget, seen_by_lang[lang])
        except Exception as e:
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

    assembled: dict[str, dict] = {}
    for lang, keys in ASSEMBLIES.items():
        if wanted and not any(k in wanted for k in keys):
            continue
        core = CORE_KEYS[lang]
        relevant_core = [k for k in core if not wanted or k in wanted]
        if any(stats.get(k, {}).get("status") == "error" for k in relevant_core):
            print(f"   跳过组装 {lang}.txt（有核心源失败）", flush=True)
            continue
        paths = [parts_dir / f"{k}.txt" for k in keys]
        dest = out_dir / f"{lang}.txt"
        assembled[lang] = _concat(paths, dest)
        print(
            f"   组装 {lang}.txt: {assembled[lang]['bytes']:,} bytes "
            f"({assembled[lang]['bytes'] / GIB:.3f} GiB)",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    dump_manifest(assembled=assembled, final=True)
    print("=== 汇总 ===", flush=True)
    for lang, info in assembled.items():
        tgt = targets.get(lang, 0)
        print(
            f"{lang}: {info['bytes']:,} bytes ({info['bytes'] / GIB:.3f} GiB) "
            f"目标 {tgt / GIB:.3f} GiB → {info['path']}",
            flush=True,
        )
    print(f"manifest: {rel(out_dir / 'manifest.json')}", flush=True)
    print(f"elapsed: {elapsed}s", flush=True)
    if errors:
        print("失败的源: " + ", ".join(errors), file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    code = main()
    # datasets/pyarrow 流式下载后可能留下非守护线程，阻止正常退出
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code or 0))
