#!/bin/bash
# 低优先级采集 data/spm_corpus_v3，成功后再编码 ext2。
# 不使用 caffeinate。路径相对项目根目录。
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
OUT="data/spm_corpus_v3"
mkdir -p "$OUT"
LOG="$OUT/run.log"
PREPARE_LOG="$OUT/prepare.log"
ENCODE_LOG="$OUT/encode.log"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=300
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

choose_proxy() {
  if curl -sS -o /dev/null --connect-timeout 3 --max-time 8 -x http://127.0.0.1:7898 -I https://hf-mirror.com; then
    export http_proxy="http://127.0.0.1:7898"
    export https_proxy="http://127.0.0.1:7898"
    export HTTP_PROXY="$http_proxy"
    export HTTPS_PROXY="$https_proxy"
    echo "proxy: http://127.0.0.1:7898"
    return
  fi
  if curl -sS -o /dev/null --connect-timeout 3 --max-time 8 -x http://127.0.0.1:7890 -I https://hf-mirror.com; then
    export http_proxy="http://127.0.0.1:7890"
    export https_proxy="http://127.0.0.1:7890"
    export HTTP_PROXY="$http_proxy"
    export HTTPS_PROXY="$https_proxy"
    echo "proxy: http://127.0.0.1:7890 (7898 不可用，已回退)"
    return
  fi
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
  echo "proxy: none (直连 hf-mirror.com)"
}

echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') start run_spm_corpus_v3 ====="
echo "root=$ROOT"
choose_proxy
echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "python=$ROOT/.venv/bin/python"

"$ROOT/.venv/bin/python" -u scripts/prepare_spm_corpus_v3.py "$@" 2>&1 | tee -a "$PREPARE_LOG"
prep_rc=${PIPESTATUS[0]}
echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') prepare exit=$prep_rc ====="
if [ "$prep_rc" -ne 0 ]; then
  echo "prepare 失败，跳过编码。可用同一命令续跑。"
  exit "$prep_rc"
fi

echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') start encode ext2 ====="
"$ROOT/.venv/bin/python" -u scripts/encode_spm_corpus_ext2.py 2>&1 | tee -a "$ENCODE_LOG"
enc_rc=${PIPESTATUS[0]}
echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') encode exit=$enc_rc ====="
exit "$enc_rc"
