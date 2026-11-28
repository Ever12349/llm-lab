#!/usr/bin/env python3
"""训练监控：检查训练过程，核准后才写入主/best 权重；异常则暂停，不自动续训。

用法（在项目根目录）：

  python scripts/watch_train.py \\
    --log checkpoints/train_mid120_spm50k.log \\
    --pid-prefix checkpoints/train_mid120_spm50k \\
    -- train.py --spm --tier mid120 --device mps --save-gate ...

`--` 后面的参数原样传给训练脚本（默认 scripts 同级的 train.py）。
看门狗本身不改模型超参；收到 SIGINT / SIGTERM 时会停掉子进程并退出。
发现异常或拒绝保存时暂停，留给用户排查，不会自动 --resume。

退出码约定（与 train.py 保持一致）：
  0  正常跑完
  1  用法 / 文件错误，或训练以错误退出
  2  MPS/数值熔断（已暂停）
  3  高损失熔断（已暂停）
  4  监控拒绝保存或等待核准失败（已暂停，主/best 未覆盖）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# 与 train.py 中的常量保持一致
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_FUSE_NUMERIC = 2
EXIT_FUSE_HIGH = 3
EXIT_PAUSED = 4

ROOT = Path(__file__).resolve().parents[1]

# 视为「用户要停」的信号：不自动续训
STOP_SIGNALS = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}

CRASH_SIGNALS = {
    signal.SIGSEGV,
    signal.SIGABRT,
    signal.SIGBUS,
    signal.SIGILL,
    signal.SIGFPE,
    signal.SIGKILL,
    signal.SIGSYS,
    signal.SIGTRAP,
}

_stop_requested = False
_stop_signal: Optional[int] = None


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _stdout_is_same_file(path: Path) -> bool:
    try:
        if not sys.stdout.isatty() and path.is_file():
            return os.fstat(sys.stdout.fileno()).st_ino == path.stat().st_ino
    except OSError:
        return False
    return False


def _log(log_path: Path, msg: str) -> None:
    line = f"[监控 {_now()}] {msg}"
    print(line, flush=True)
    if _stdout_is_same_file(log_path):
        return
    try:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
    except OSError as e:
        print(f"[监控] 写日志失败 {log_path}: {e}", file=sys.stderr, flush=True)


def _handle_stop(signum: int, _frame: Any) -> None:
    global _stop_requested, _stop_signal
    _stop_requested = True
    _stop_signal = signum


def _write_pid(path: Path, pid: int) -> None:
    path.write_text(f"{pid}\n", encoding="utf-8")


def _arg_value(argv: list, flag: str) -> Optional[str]:
    prefix = flag + "="
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(prefix):
            return a[len(prefix) :]
    return None


def _has_flag(argv: list, flag: str) -> bool:
    return flag in argv or any(a.startswith(flag + "=") for a in argv)


def _ensure_flag(argv: list, flag: str) -> list:
    if _has_flag(argv, flag):
        return list(argv)
    return list(argv) + [flag]


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _store_rel(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix() if not path.is_absolute() else path.name


def _unlink_if_exists(path: Path) -> None:
    path = Path(path)
    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def inspect_ckpt(path: Path) -> Tuple[int, Optional[float], Optional[float]]:
    """读 ckpt 的 iter 与 train/val loss；失败则抛异常。"""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    try:
        it = int(ckpt.get("iter", -1))
        metrics = ckpt.get("metrics") or {}
        train = metrics.get("train")
        val = metrics.get("val")
        train_f = float(train) if train is not None else None
        val_f = float(val) if val is not None else None
    finally:
        del ckpt
    return it, train_f, val_f


def ckpt_is_sane(
    path: Path,
    *,
    eps: float = 1e-6,
) -> Tuple[bool, str, Optional[int], Optional[float], Optional[float]]:
    """checkpoint 必须存在，iter 有效，loss 有限且不接近 0。"""
    shown = _store_rel(path)
    if not path.is_file():
        return False, f"找不到 checkpoint: {shown}", None, None, None
    try:
        it, train, val = inspect_ckpt(path)
    except Exception as e:  # noqa: BLE001
        return False, f"无法读取 {shown}: {e}", None, None, None
    if it < 0:
        return False, f"{shown} 没有有效的 iter（得到 {it}）", it, train, val
    losses = [x for x in (train, val) if x is not None]
    if not losses:
        return False, f"{shown} 没有 train/val 指标，拒绝保存/续训", it, train, val
    for name, x in (("train", train), ("val", val)):
        if x is None:
            continue
        if not math.isfinite(x):
            return False, f"{shown} 的 {name}={x!r} 非有限值", it, train, val
        if abs(x) < eps:
            return False, f"{shown} 的 {name}={x!r} 接近 0（疑似损坏）", it, train, val
    return True, "ok", it, train, val


def classify_exit(rc: int) -> str:
    if rc == EXIT_OK:
        return "ok"
    if rc == EXIT_FUSE_NUMERIC:
        return "numeric"
    if rc == EXIT_FUSE_HIGH:
        return "high"
    if rc == EXIT_ERROR:
        return "error"
    if rc == EXIT_PAUSED:
        return "paused"
    if rc < 0:
        sig = -rc
        if sig in STOP_SIGNALS:
            return "stop"
        return "crash"
    return "crash"


def describe_exit(rc: int, kind: str) -> str:
    if rc < 0:
        sig = -rc
        try:
            name = signal.Signals(sig).name
        except ValueError:
            name = f"signal {sig}"
        extra = {
            "stop": "视为手动停止",
            "crash": "视为崩溃；已暂停，不自动续训",
        }.get(kind, "")
        return f"被信号终止 {name}（退出状态 {rc}）{('，' + extra) if extra else ''}"
    labels = {
        "ok": f"正常结束（退出码 {rc}）",
        "numeric": f"MPS/数值熔断（退出码 {rc}），已暂停",
        "high": f"高损失熔断（退出码 {rc}），已暂停",
        "error": f"训练脚本报错（退出码 {rc}），已暂停",
        "paused": f"监控未核准保存或训练自行暂停（退出码 {rc}）",
        "crash": f"意外退出码 {rc}，已暂停，不自动续训",
    }
    return labels.get(kind, f"退出码 {rc}")


def last_healthy_iter(log_path: Path, start_offset: int, fallback: int) -> int:
    """从本轮日志里找最后一次看起来正常的 iter（供人工排查）。"""
    pat = re.compile(r"iter\s+(\d+)\s+\|\s+loss\s+([0-9.]+)")
    last = fallback
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(start_offset)
            for line in f:
                m = pat.search(line)
                if not m:
                    continue
                loss = float(m.group(2))
                if math.isfinite(loss) and loss > 1e-6:
                    last = int(m.group(1))
    except OSError:
        return fallback
    return last


def terminate_child(proc: subprocess.Popen, log_path: Path, grace: float = 30.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        try:
            proc.terminate()
        except OSError:
            return
    t0 = time.time()
    while proc.poll() is None and (time.time() - t0) < grace:
        time.sleep(0.2)
    if proc.poll() is None:
        _log(log_path, f"训练进程 {proc.pid} 未在 {grace:g}s 内退出，改为 SIGKILL。")
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            try:
                proc.kill()
            except OSError:
                pass
        proc.wait(timeout=5)


def _pending_paths(main: Path) -> tuple[Path, Path, Path]:
    return (
        main.with_name(main.stem + ".pending.pt"),
        main.with_name(main.stem + ".save_request.json"),
        main.with_name(main.stem + ".save_decision.json"),
    )


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".promoting")
    shutil.copy2(src, tmp)
    tmp.replace(dest)


def _rotate_weight_only(main_path: Path, pending: Path, keep: int, it: int, log_path: Path) -> None:
    if keep <= 0:
        return
    import torch

    rot_path = main_path.with_name(f"{main_path.stem}_rot_{it}.pt")
    try:
        ckpt = torch.load(pending, map_location="cpu", weights_only=False)
        rot_payload = {k: v for k, v in ckpt.items() if k != "optimizer"}
        rot_payload["weight_only"] = True
        torch.save(rot_payload, rot_path)
        del ckpt
        _log(log_path, f"已写旋转备份（仅权重）→ {rot_path}")
    except Exception as e:  # noqa: BLE001
        _log(log_path, f"写旋转备份失败（主 ckpt 已保存）: {e}")
        return
    rots = sorted(
        main_path.parent.glob(f"{main_path.stem}_rot_*.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    while len(rots) > keep:
        old = rots.pop(0)
        try:
            old.unlink()
            _log(log_path, f"已删除旧旋转备份 → {old}")
        except OSError as e:
            _log(log_path, f"无法删除旧旋转备份 {old}: {e}")


def review_request(request: dict, pending: Path) -> tuple[bool, str]:
    """检查待保存权重是否合格。不通过则不得写入主/best。"""
    eps = float(request.get("loss_fuse_eps") or 1e-6)
    high = float(request.get("loss_fuse_high") or 0.0)
    ok, reason, it, train, val = ckpt_is_sane(pending, eps=eps)
    if not ok:
        return False, reason
    req_it = int(request.get("iter", -1))
    if it != req_it:
        return False, f"pending iter={it} 与请求 iter={req_it} 不一致"
    if high > 0:
        for name, x in (("train", train), ("val", val)):
            if x is not None and x > high:
                return False, f"pending 的 {name}={x:.4f} 高于阈值 {high:g}"
    grad = request.get("grad_norm")
    if grad is not None:
        try:
            g = float(grad)
        except (TypeError, ValueError):
            return False, f"请求里的 grad_norm 无效: {grad!r}"
        if not math.isfinite(g):
            return False, f"grad_norm={g!r} 非有限值"
        if g > 100.0:
            return False, f"grad_norm={g:.4f} > 100，拒绝保存"
    prev = request.get("best_val_so_far")
    if prev is not None and val is not None:
        try:
            prev_f = float(prev)
            # 比历史 best 差很多时仍允许写主 ckpt（可能只是波动），但不作为失败条件
            _ = prev_f
        except (TypeError, ValueError):
            pass
    return True, "ok"


def _write_decision(decision_path: Path, request_path: Path, data: dict) -> None:
    """先写决策再删请求，训练进程读决策；请求必须清掉以免下次误触发。"""
    _atomic_write_json(decision_path, data)
    _unlink_if_exists(request_path)


def handle_save_request(ckpt_path: Path, log_path: Path) -> Optional[str]:
    """若有待核准请求则处理。返回 'reject' 表示应暂停训练；None 表示无需动作或已核准。"""
    main = Path(ckpt_path)
    pending, request_path, decision_path = _pending_paths(main)
    if not request_path.is_file():
        return None
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        _log(log_path, f"无法读取保存请求 {_store_rel(request_path)}: {e}。拒绝保存并暂停。")
        _write_decision(
            decision_path,
            request_path,
            {"decision": "reject", "iter": -1, "reason": f"无法读取保存请求: {e}"},
        )
        return "reject"
    it = int(request.get("iter", -1))
    if decision_path.is_file():
        try:
            existing = json.loads(decision_path.read_text(encoding="utf-8"))
            if int(existing.get("iter", -1)) == it and existing.get("decision") in (
                "approve",
                "reject",
            ):
                return "reject" if existing.get("decision") == "reject" else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    pending_rel = request.get("pending")
    pending_path = _resolve(pending_rel) if pending_rel else pending
    if not pending_path.is_file():
        _log(
            log_path,
            f"发现过期保存请求 iter={it}（{_store_rel(pending_path)} 不存在），"
            "忽略并删除请求，不暂停训练。",
        )
        _unlink_if_exists(request_path)
        return None
    _log(
        log_path,
        f"收到保存请求 iter={it} train={request.get('train')} "
        f"val={request.get('val')} grad_norm={request.get('grad_norm')}，开始检查。",
    )
    ok, reason = review_request(request, pending_path)
    if not ok:
        _log(log_path, f"保存检查未通过：{reason}。拒绝写入主/best，暂停训练。")
        _write_decision(
            decision_path,
            request_path,
            {"decision": "reject", "iter": it, "reason": reason, "approved_best": False},
        )
        return "reject"

    want_best = bool(request.get("want_best"))
    try:
        _atomic_copy(pending_path, main)
        if want_best:
            best = _resolve(request["best"]) if request.get("best") else Path(str(main).replace(".pt", "_best.pt"))
            _atomic_copy(pending_path, best)
        keep = int(request.get("ckpt_rotate") or 0)
        _rotate_weight_only(main, pending_path, keep, it, log_path)
        _unlink_if_exists(pending_path)
    except Exception as e:  # noqa: BLE001
        _log(log_path, f"核准通过但写入主/best 失败: {e}。拒绝并暂停，以免状态不清。")
        _write_decision(
            decision_path,
            request_path,
            {"decision": "reject", "iter": it, "reason": f"写入失败: {e}", "approved_best": False},
        )
        return "reject"

    _write_decision(
        decision_path,
        request_path,
        {
            "decision": "approve",
            "iter": it,
            "reason": "ok",
            "approved_best": want_best,
        },
    )
    extra = f"，并更新 best-val" if want_best else ""
    _log(log_path, f"已核准 iter={it}，已写入主 checkpoint{extra}。")
    return None


def parse_args(argv: list) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="训练监控：核准后才保存主/best，异常则暂停，不自动续训",
    )
    p.add_argument(
        "--log",
        required=True,
        help="训练日志路径（追加写入；监控记录也写到这里）",
    )
    p.add_argument(
        "--pid-prefix",
        required=True,
        help="pid/cmd 文件前缀，例如 checkpoints/train_mid120_spm50k",
    )
    p.add_argument(
        "--settle-seconds",
        type=float,
        default=25.0,
        help="（已忽略）旧版熔断后等待秒数；现在异常即暂停，不再自动续训",
    )
    p.add_argument(
        "--max-consecutive",
        type=int,
        default=3,
        help="（已忽略）旧版连续无进展重启上限",
    )
    p.add_argument(
        "--max-total-restarts",
        type=int,
        default=10,
        help="（已忽略）旧版自动重启总次数上限",
    )
    p.add_argument(
        "--progress-iters",
        type=int,
        default=500,
        help="（已忽略）旧版“有进展”步数阈值",
    )
    p.add_argument(
        "--python",
        default=sys.executable,
        help="用来启动 train.py 的 Python（默认：当前解释器）",
    )
    p.add_argument(
        "train_argv",
        nargs=argparse.REMAINDER,
        help="传给训练脚本的参数；请用 -- 分隔，例如 -- train.py --spm --tier mid120 ...",
    )
    return p.parse_args(argv)


def main(argv: list | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    log_path = Path(args.log)
    prefix = Path(args.pid_prefix)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    train_argv = list(args.train_argv)
    if train_argv and train_argv[0] == "--":
        train_argv = train_argv[1:]
    if not train_argv:
        print("[错误] 请在 -- 后面给出训练命令，例如: -- train.py --spm --tier mid120 ...", file=sys.stderr)
        return EXIT_ERROR

    if train_argv[0].endswith(".py") or train_argv[0] == "train.py":
        train_script = train_argv[0]
        train_args = train_argv[1:]
    else:
        train_script = "train.py"
        train_args = train_argv

    ckpt_s = _arg_value(train_args, "--checkpoint")
    if not ckpt_s:
        print("[错误] 训练参数里需要 --checkpoint，监控要靠它核准保存。", file=sys.stderr)
        return EXIT_ERROR
    ckpt_path = Path(ckpt_s)

    if ckpt_path.is_file() and not _has_flag(train_args, "--resume"):
        _log(
            log_path,
            f"主 ckpt 已存在（{ckpt_path}），但命令没有 --resume。"
            "为防止覆盖好权重，监控拒绝启动。请加上 --resume。",
        )
        return EXIT_ERROR

    if _has_flag(train_args, "--probe"):
        _log(log_path, "命令带有 --probe，探路模式不会写主/best，监控仍会在异常时暂停。")
    else:
        train_args = _ensure_flag(train_args, "--save-gate")

    watchdog_pid_path = Path(str(prefix) + ".watchdog.pid")
    train_pid_path = Path(str(prefix) + ".pid")
    _write_pid(watchdog_pid_path, os.getpid())

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)
    try:
        signal.signal(signal.SIGHUP, _handle_stop)
    except OSError:
        pass

    project_root = Path.cwd()
    _log(
        log_path,
        f"监控启动 PID={os.getpid()}，日志={log_path}，主 ckpt={ckpt_path}。"
        "主/best 必须检查合格后才写入；异常即暂停，不会自动续训。",
    )

    if ckpt_path.is_file():
        ok, reason, it, train, val = ckpt_is_sane(ckpt_path)
        if not ok:
            _log(log_path, f"启动前检查已有主 ckpt 未通过：{reason}。停止，不启动训练。")
            return EXIT_ERROR
        metrics_s = (
            f"iter={it}, train={train:.4f}, val={val:.4f}"
            if train is not None and val is not None
            else f"iter={it}"
        )
        _log(log_path, f"启动训练：从已有权重续训 {metrics_s}。")
        cmd = [args.python, "-u", train_script] + train_args
        if not _has_flag(train_args, "--resume"):
            cmd.append("--resume")
    else:
        _log(log_path, "启动训练：主 ckpt 尚不存在，从头训练。")
        cmd = [args.python, "-u", train_script] + train_args

    start_offset = log_path.stat().st_size if log_path.is_file() else 0
    log_f = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as e:
        log_f.close()
        _log(log_path, f"无法启动训练进程: {e}")
        return EXIT_ERROR
    _write_pid(train_pid_path, proc.pid)
    _log(log_path, f"训练进程已启动 PID={proc.pid}：{' '.join(cmd)}")

    rc: Optional[int] = None
    rejected = False
    while True:
        if _stop_requested:
            terminate_child(proc, log_path)
            rc = proc.poll()
            name = (
                signal.Signals(_stop_signal).name
                if _stop_signal is not None
                else "signal"
            )
            _log(
                log_path,
                f"收到 {name}，已停止训练进程（退出码 {rc!r}），不再拉起。",
            )
            log_f.close()
            return EXIT_OK
        action = handle_save_request(ckpt_path, log_path)
        if action == "reject":
            rejected = True
            terminate_child(proc, log_path)
            rc = proc.poll()
            _log(
                log_path,
                f"因保存未核准已暂停训练（退出码 {rc!r}）。主/best 未被本次请求覆盖，请排查后再决定。",
            )
            log_f.close()
            return EXIT_PAUSED
        rc = proc.poll()
        if rc is not None:
            # 进程退出前可能刚写出请求，再处理一次
            action = handle_save_request(ckpt_path, log_path)
            if action == "reject":
                rejected = True
            break
        time.sleep(0.5)
    log_f.close()

    kind = classify_exit(rc if rc is not None else EXIT_ERROR)
    _log(log_path, f"训练进程 PID={proc.pid} 退出：{describe_exit(rc, kind)}。")
    if rejected or kind == "paused":
        return EXIT_PAUSED
    if kind == "ok":
        _log(log_path, "训练正常结束，监控退出。")
        return EXIT_OK
    if kind == "high":
        _log(log_path, "高损失熔断，已暂停。请人工检查日志和权重后再决定。")
        return EXIT_FUSE_HIGH
    if kind == "numeric":
        _log(log_path, "数值/MPS 熔断，已暂停，不自动续训。请排查后再决定。")
        return EXIT_FUSE_NUMERIC
    if kind == "error":
        _log(log_path, "训练脚本以错误码 1 退出，已暂停。")
        return EXIT_ERROR
    if kind == "stop":
        _log(log_path, "训练进程被中断信号结束，视为手动停止。")
        return EXIT_OK
    _log(log_path, "训练异常退出，已暂停，不自动续训。")
    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
