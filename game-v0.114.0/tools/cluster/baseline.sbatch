#!/usr/bin/env bash
# 零样本基线（CPU 节点）：发布的网络在本目录的游戏版本上贪心打固定种子（tools/ability_test.py，CPU 推理、按分片并行），
# 之后用 paper/scripts/paper_stats.py 与论文的逐局结果配对比较。结果在 $AD_OUT（runs_s*.jsonl，可断点续打）。
# 环境变量：AD_CKPT、AD_CHAR、AD_OUT（必填）；AD_SEEDS（种子池，默认仓库根目录的 seeds/RV1.json）、AD_RUNS（默认 1000）、
#          AD_SHARDS × AD_ENVS（默认 32 × 6）、AD_REQ（reset 附加项，JSON；默认不加）
#SBATCH -p cpu-mid
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 06:00:00
set -uo pipefail
: "${AD_REPO:?用 tools/cluster/submit.sh 提交}"; : "${AD_CKPT:?}"; : "${AD_CHAR:?}"; : "${AD_OUT:?}"
. "$AD_REPO/tools/cluster/env.sh"
mkdir -p "$AD_OUT"
SEEDS=${AD_SEEDS:-$AD_REPO/../seeds/RV1.json}
N=${AD_SHARDS:-32}
echo "$(date '+%F %T') $(hostname)：$AD_CHAR $(basename "$AD_CKPT")，$SEEDS 前 ${AD_RUNS:-1000} 个，$N 分片 × ${AD_ENVS:-6} 引擎，附加 ${AD_REQ:-无}" | tee -a "$AD_OUT/baseline.out"
EXTRA=(); [ -n "${AD_REQ:-}" ] && EXTRA=(--req-extra "$AD_REQ")
for k in $(seq 0 $((N - 1))); do
  "$AD_PY" -I "$AD_REPO/tools/ability_test.py" --ckpt "$AD_CKPT" --character "$AD_CHAR" --out "$AD_OUT" --asc 10-10 \
      --runs "${AD_RUNS:-1000}" --seeds-file "$SEEDS" --shard "$k/$N" --envs "${AD_ENVS:-6}" --device cpu "${EXTRA[@]}" \
      >> "$AD_OUT/shard_$k.log" 2>&1 &
done
wait
cat "$AD_OUT"/runs_s*.jsonl | "$AD_PY" -c "
import json, sys
rs = [json.loads(l) for l in sys.stdin if l.strip()]
w = sum(1 for r in rs if r.get('win') or r.get('victory'))
print(f'完成 {len(rs)} 局，通关 {w}（{100 * w / max(1, len(rs)):.1f}%）')" | tee -a "$AD_OUT/baseline.out"
