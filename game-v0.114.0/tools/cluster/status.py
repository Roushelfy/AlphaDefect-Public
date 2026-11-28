"""训练线的状态摘要（集群上机，2026-11-28）：读运行目录的 log.jsonl、collector/collector.json、bridge_addr.json，打印最近几版的关键读数。

    python3 tools/cluster/status.py <运行目录> [--last 5]
只读、不依赖 torch，登录节点上也能跑。看什么：
  sps（决策/秒）、t_collect 与 t_learn（前者明显大于 0.5 秒是采集慢，接近 0 而 stale 多是学习慢）、
  入训比例（用掉的步 ÷ 收到的步）、远程用掉的步、近似 KL 与裁剪比例、整局胜率（采样出手，不是贪心评测）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def tail_jsonl(path: Path, n: int) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    out = []
    for l in lines:
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--last", type=int, default=5)
    a = ap.parse_args()
    run = Path(a.run_dir)
    now = time.time()
    addr = run / "bridge_addr.json"
    if addr.exists():
        d = json.loads(addr.read_text())
        print(f"学习端地址 {d['host']}:{d['port']}（{now - d['time']:.0f} 秒前写入）")
    else:
        print("还没有 bridge_addr.json（学习进程没开桥，或还没启动）")
    recs = tail_jsonl(run / "log.jsonl", a.last)
    if not recs:
        print("log.jsonl 还没有记录")
    for r in recs:
        used = r.get("used_steps") or r.get("steps")
        print(f"v{r.get('version')} {time.strftime('%H:%M:%S', time.localtime(r.get('time', 0)))}  sps {r.get('sps')}  "
              f"t_collect {r.get('t_collect')}  t_learn {r.get('t_learn')}  stale {r.get('stale_steps')}  dropped {r.get('dropped')}  "
              f"remote_used {r.get('remote_used')}  kl {r.get('approx_kl')}  clip {r.get('clip_frac')}  "
              f"整局胜率(采样) {r.get('run_win_rate')}  局数 {r.get('episodes')}")
    if recs:
        print(f"最后一版距今 {now - recs[-1].get('time', now):.0f} 秒；累计 {recs[-1].get('total_steps'):,} 决策")
    for cj in sorted(run.glob("collector*/collector.json")):
        c = json.loads(cj.read_text())
        # 连接、权重的错误是最近一次断线留下的，重连后仍在文件里：只在断开时显示；采集进程的错误总是显示
        err = [] if c.get("connected") else [c.get("traj_err"), c.get("weights_err")]
        err = [e for e in err + [c.get("actor_err")] if e]
        print(f"远程采集 {cj.parent.name}：连接 {c.get('connected')}，权重 v{c.get('version')}，存活 {c.get('alive')}/{c.get('actors')} 个采集进程，"
              f"已送 {c.get('sent')} 条（{c.get('sent_mb', 0):.0f} MB），{now - c.get('time', now):.0f} 秒前更新；"
              f"错误：{'；'.join(err) or '无'}（采集进程出错累计 {c.get('actor_errs', 0)} 次）")
    stop = run / "STOP"
    if stop.exists():
        print(f"有 STOP 标记：{stop.read_text()[:300]}")


if __name__ == "__main__":
    main()
