#!/usr/bin/env bash
# 提交 tools/cluster/ 的作业：bash tools/cluster/submit.sh <作业名> [sbatch 参数 ...]
#   作业名：learner、collector、bench_cpu、bench_gpu（对应 <作业名>.sbatch）
#   作业要的参数用环境变量传（sbatch --export=ALL）：learner / collector 要 AD_RUN（运行目录），其余见各 .sbatch 开头。
#   日志：$AD_DATA/logs/slurm/<作业名>-<作业号>.out
# 例：AD_RUN=$AD_DATA/runs/fool-ft bash tools/cluster/submit.sh learner -p rtx-mid
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export AD_REPO=$(cd "$HERE/../.." && pwd)
. "$HERE/env.sh"
kind=${1:?要给作业名（learner、collector、bench_cpu、bench_gpu）}; shift
[ -f "$HERE/$kind.sbatch" ] || { echo "没有 $HERE/$kind.sbatch"; exit 1; }
mkdir -p "$AD_DATA/logs/slurm"
sbatch --export=ALL -J "ad-$kind" -o "$AD_DATA/logs/slurm/%x-%j.out" "$@" "$HERE/$kind.sbatch"
