#!/usr/bin/env bash
# GPU 节点测速（1 张卡、16 核）：1. 显卡推理 fp32 / bf16 / 打包注意力（fast）的速度与一致性（infer_check.py）；
# 2. 本机采集 + 学习（tools/remote/bench.py，与 train.py 相同的 PPO 更新），给出学习一次的耗时与本机采集吞吐。
# 结果在 $AD_DATA/logs/bench/gpu-<作业号>/。环境变量：AD_CFG、AD_CKPT、AD_CHAR（默认 FOOL）、AD_REQ（infer_check 的 reset 附加项）、
#   AD_GRID（默认 2x16,3x16,4x12）、AD_BENCH_ARGS（追加给 bench.py 的参数）、AD_CFGS（另测的配置，空格分隔，如打开 actor_fast 的那份）
#SBATCH -p rtx-mid
# RTX 集群的用量规定（管理员 2026-11-28 提醒；Slurm 本身不拦）：每张卡最多 16 个 CPU 核、119.5 GB 内存。多要核、内存就得按比例多要卡
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=112G
#SBATCH -t 03:00:00
set -uo pipefail
: "${AD_REPO:?用 tools/cluster/submit.sh 提交}"; : "${AD_CFG:?要给 AD_CFG}"; : "${AD_CKPT:?要给 AD_CKPT}"
. "$AD_REPO/tools/cluster/env.sh"
OUT=$AD_DATA/logs/bench/gpu-${SLURM_JOB_ID:-$$}; mkdir -p "$OUT"
MPS_DIR=/tmp/ad-mps-${SLURM_JOB_ID:-$$}
export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && trap 'echo quit | nvidia-cuda-mps-control; rm -rf "$MPS_DIR"' EXIT
REQ=${AD_REQ:-}
[ -n "$REQ" ] || REQ='{"loop_cut": true, "stall_turns": 20}'
{
  echo "== $(hostname) $(date)：$(nproc) 个可用核；显卡 $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
  "$AD_PY" -I "$AD_REPO/tools/cluster/infer_check.py" --ckpt "$AD_CKPT" --character "${AD_CHAR:-FOOL}" --frames 3000 --envs 24 --device cuda \
      --batches 16,32,64,128 --req-extra "$REQ" --out "$OUT/infer_cuda.json"
  for C in "$AD_CFG" ${AD_CFGS:-}; do
    echo "== bench.py：$C"
    "$AD_PY" -I "$AD_REPO/tools/remote/bench.py" --config "$C" --ckpt "$AD_CKPT" --no-eval --no-pin --engine-s 0 \
        --grid "${AD_GRID:-2x16,3x16,4x12}" ${AD_BENCH_ARGS:-} --out "$OUT/$(basename "$(dirname "$C")")"
  done
} 2>&1 | tee "$OUT/bench_gpu.log"
