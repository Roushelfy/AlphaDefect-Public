#!/usr/bin/env bash
# 学习端作业（GPU 节点）：学习进程 + 本机采集进程（显卡推理），开桥接收 CPU 节点的远程采集（collector.sbatch）。
# 取代租用机上的 start_train.sh + cron 守护（tools/remote/）：
#   - 从运行目录的 latest.pt 续跑（第一次用 tools/cluster/init_run.py 建）；被抢占时 Slurm 发 SIGTERM，学习进程先存检查点再退出，
#     --requeue 让作业重新排队，换了节点也照样续跑；对外地址写到 $AD_RUN/bridge_addr.json，远程采集自己跟过去。
#   - 学习进程意外退出（不是收到 SIGTERM、运行目录也没有 STOP）时，30 秒后在本作业里重新拉起，一小时内最多 AD_MAX_RESTARTS 次。
#   - CUDA MPS 用本作业自己的管道目录（默认的 /tmp/nvidia-mps 是整台机器共用的，别的用户的作业也在这台机器上）。
#   - 检查点备份（取代 cron 的 ckpt_backup.sh）：作业每次开始（含重排队后）、每次意外退出后重新拉起前各带标记备份一次；
#     运行中每 AD_BACKUP_MIN 分钟备份一次（检查点没变就跳过），$AD_RUN/backups/ 里保留最近 AD_BACKUP_KEEP 份（每份约 0.44 GB）。
# 环境变量：AD_RUN（运行目录，必填）、AD_BRIDGE_PORT（默认按作业号取 40000–59999）、AD_EXTRA（追加给 train_defect.py 的参数）、
#          MPS（1 开、0 关，默认 1）、AD_MAX_RESTARTS（默认 6）、AD_BACKUP_MIN（默认 30，0 为不定时备份）、AD_BACKUP_KEEP（默认 48）
# 停止：touch $AD_RUN/STOP 后 scancel（学习进程收到 SIGTERM 会先存检查点）；继续：rm STOP 再提交。
#SBATCH -p rtx-mid
# RTX 集群的用量规定（管理员 2026-11-28 提醒；Slurm 本身不拦）：每张卡最多 16 个 CPU 核、119.5 GB 内存。多要核、内存就得按比例多要卡
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=112G
#SBATCH -t 7-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
: "${AD_REPO:?用 tools/cluster/submit.sh 提交}"; : "${AD_RUN:?要给 AD_RUN（运行目录）}"
. "$AD_REPO/tools/cluster/env.sh"
RUN=$AD_RUN
log() { echo "$(date '+%F %T') [作业 ${SLURM_JOB_ID:-?} $(hostname)] $*" | tee -a "$RUN/train.out"; }
[ -f "$RUN/train_config.json" ] || { echo "没有 $RUN/train_config.json（先用 tools/cluster/init_run.py 建运行目录）"; exit 1; }
[ -f "$RUN/STOP" ] && { log "有 STOP 标记，不启动（rm $RUN/STOP 后再提交）"; exit 0; }
if [ ! -f "$RUN/bridge_token" ]; then
  (umask 077; "$AD_PY" -c "import secrets; print(secrets.token_hex(32))" > "$RUN/bridge_token")
fi
chmod 600 "$RUN/bridge_token"
PORT=${AD_BRIDGE_PORT:-$((40000 + ${SLURM_JOB_ID:-0} % 20000))}
rm -f "$RUN/bridge_addr.json"      # 旧地址作废；学习进程开桥后写新的

MPS_DIR=/tmp/ad-mps-${SLURM_JOB_ID:-$$}
MPS_ON=0
if [ "${MPS:-1}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && MPS_ON=1 && log "已启动本作业的 CUDA MPS（$MPS_DIR）"
fi
backup() {     # backup [标记]：标记为空时是定时备份（检查点没变就跳过）
  RUN_DIR="$RUN" KEEP="${AD_BACKUP_KEEP:-48}" TAG="${1:-}" bash "$AD_REPO/tools/remote/ckpt_backup.sh" >> "$RUN/train.out" 2>&1 \
    || log "备份失败（标记 ${1:-定时}）"
}
[ -f "$RUN/latest.pt" ] && { backup "start-${SLURM_JOB_ID:-x}-r${SLURM_RESTART_COUNT:-0}"; log "已备份开训前的检查点（$(tail -1 "$RUN/backups/backup.log" 2>/dev/null)）"; }
BK_PID=
if [ "${AD_BACKUP_MIN:-30}" -gt 0 ]; then
  ( trap 'exit 0' TERM; while sleep $(( ${AD_BACKUP_MIN:-30} * 60 )); do backup; done ) &
  BK_PID=$!
fi
PID=
TERMED=0
cleanup() {
  [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null && { kill -TERM "$PID"; wait "$PID"; }
  [ -n "$BK_PID" ] && kill "$BK_PID" 2>/dev/null
  [ "$MPS_ON" = 1 ] && echo quit | nvidia-cuda-mps-control >/dev/null 2>&1
  rm -rf "$MPS_DIR"
}
trap 'TERMED=1; log "收到 SIGTERM（抢占或 scancel），等学习进程存检查点"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null' TERM
trap cleanup EXIT

cd "$AD_REPO/python"
starts=()
while :; do
  log "启动学习进程：配置 $RUN/train_config.json，桥接端口 $PORT，重排队次数 ${SLURM_RESTART_COUNT:-0} ${AD_EXTRA:-}"
  "$AD_PY" -I train_defect.py --config "$RUN/train_config.json" --run-dir "$RUN" \
      --bridge-port "$PORT" --bridge-token-file "$RUN/bridge_token" --bridge-addr-file "$RUN/bridge_addr.json" \
      ${AD_EXTRA:-} >> "$RUN/train.out" 2>&1 &
  PID=$!; echo "$PID" > "$RUN/learner.pid"
  wait "$PID"; rc=$?
  # 收到 TERM 时 wait 会提前返回：再等学习进程真正退出（它在存检查点）
  while kill -0 "$PID" 2>/dev/null; do wait "$PID"; rc=$?; done
  PID=
  log "学习进程退出，返回码 $rc"
  [ "$TERMED" = 1 ] && exit 0
  [ -f "$RUN/STOP" ] && { log "有 STOP 标记（$(head -c 300 "$RUN/STOP")），不再拉起"; exit 0; }
  now=$(date +%s); starts+=("$now")
  recent=0; for t in "${starts[@]}"; do [ $((now - t)) -lt 3600 ] && recent=$((recent + 1)); done
  if [ "$recent" -gt "${AD_MAX_RESTARTS:-6}" ]; then log "一小时内已重启 $recent 次，停下等人看（train.out）"; exit 1; fi
  pkill -u "$(id -u)" -f "$AD_REPO/engine/Sts2Headless/bin/[R]elease/net9.0/Sts2Headless.dll serve" 2>/dev/null
  backup "restart-rc$rc"
  sleep 30
done
