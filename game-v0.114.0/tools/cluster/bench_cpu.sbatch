#!/usr/bin/env bash
# CPU 节点测速（整台独占）：1. 只有引擎（随机策略）的吞吐上限；2. 真实采集进程（CPU 推理、检查点、训练配置）在不同
# “采集进程 × 每进程引擎”组合下的吞吐（tools/remote/bench.py --collect-only）。结果在 $AD_DATA/logs/bench/cpu-<作业号>/。
# 环境变量：AD_CFG（训练配置，如 init_run.py --config-only 写的）、AD_CKPT（权重）、AD_CHAR（引擎测试的角色，默认 FOOL）、
#          AD_GRID（默认 48x4,64x4,96x2,96x3,128x2）、AD_ENGINES（引擎测试的引擎数，默认 "96 192 288"）
#SBATCH -p cpu-mid
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 03:00:00
set -uo pipefail
: "${AD_REPO:?用 tools/cluster/submit.sh 提交}"; : "${AD_CFG:?要给 AD_CFG}"; : "${AD_CKPT:?要给 AD_CKPT}"
. "$AD_REPO/tools/cluster/env.sh"
OUT=$AD_DATA/logs/bench/cpu-${SLURM_JOB_ID:-$$}; mkdir -p "$OUT"
{
  echo "== $(hostname) $(date)：$(nproc) 个逻辑核；$(free -g | awk '/Mem/{print $2}') GB；ulimit -n $(ulimit -n)，-u $(ulimit -u)"
  lscpu | grep -E "Model name|Socket|NUMA node\(s\)"
  cd "$AD_REPO/python"
  for n in ${AD_ENGINES:-96 192 288}; do
    STS2_CHARS=${AD_CHAR:-FOOL} "$AD_PY" -I bench_async.py "$n" 20 run
  done
  "$AD_PY" -I "$AD_REPO/tools/remote/bench.py" --config "$AD_CFG" --ckpt "$AD_CKPT" --device cpu --collect-only --no-eval \
      --engine-s 0 --grid "${AD_GRID:-48x4,64x4,96x2,96x3,128x2}" ${AD_BENCH_ARGS:-} --out "$OUT"
} 2>&1 | tee "$OUT/bench_cpu.log"
