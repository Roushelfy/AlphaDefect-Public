#!/usr/bin/env bash
# 远程采集作业（CPU 节点）：tools/remote/remote_actors.py，CPU 推理；按 $AD_RUN/bridge_addr.json 找学习端（学习作业换节点也跟得上），
# 配置直接读学习端运行目录里的 train_config.json（打法、课程、奖励与主线完全一致）。
# 环境变量：AD_RUN（学习端运行目录，必填）、AD_ACTORS / AD_ENVS（采集进程数 × 每进程引擎数，按 bench_cpu 的结果定）、
#          AD_THREADS（每个采集进程的 torch 线程数，默认 1）、AD_RANK0（采集进程编号起点，默认 100，与学习端本机的不重叠）
#SBATCH -p cpu-mid
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 7-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
: "${AD_REPO:?用 tools/cluster/submit.sh 提交}"; : "${AD_RUN:?要给 AD_RUN（学习端运行目录）}"
: "${AD_ACTORS:?要给 AD_ACTORS}"; : "${AD_ENVS:?要给 AD_ENVS}"
. "$AD_REPO/tools/cluster/env.sh"
COLL=${AD_COLL_DIR:-$AD_RUN/collector}
mkdir -p "$COLL"
echo "$(date '+%F %T') [作业 ${SLURM_JOB_ID:-?} $(hostname)] 远程采集 ${AD_ACTORS} × ${AD_ENVS}，线程 ${AD_THREADS:-1}" | tee -a "$COLL/collector.out"
exec "$AD_PY" -I "$AD_REPO/tools/remote/remote_actors.py" --config "$AD_RUN/train_config.json" --run-dir "$COLL" \
    --host-file "$AD_RUN/bridge_addr.json" --token-file "$AD_RUN/bridge_token" --device cpu \
    --actors "$AD_ACTORS" --envs "$AD_ENVS" --threads "${AD_THREADS:-1}" --rank0 "${AD_RANK0:-100}" >> "$COLL/collector.out" 2>&1
