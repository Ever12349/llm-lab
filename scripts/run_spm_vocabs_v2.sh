#!/bin/bash
# 在项目根目录低负载启动 v2 词表训练。
# 若 ext2 编码仍在跑，脚本会等待它结束，不会杀掉编码或 mid120。
# caffeinate 只用 -ims；nice 20 + taskpolicy -b。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/spm_vocabs_v2
LOG="data/spm_vocabs_v2/train.log"
echo "starting train_spm_vocabs_v2 at $(date '+%Y-%m-%d %H:%M:%S %z')" >> "$LOG"
echo "cwd=$ROOT" >> "$LOG"
exec nice -n 20 taskpolicy -b caffeinate -ims \
  "$ROOT/.venv/bin/python" -u scripts/train_spm_vocabs_v2.py --wait-encode "$@" \
  >> "$LOG" 2>&1
