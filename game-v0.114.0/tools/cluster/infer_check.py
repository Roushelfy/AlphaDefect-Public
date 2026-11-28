"""采集推理的测速与一致性检查（集群上机，2026-11-28；config.actor_fast / actor_bf16 上线前用）。

1. 用检查点按策略抽样打整局，收集 --frames 个真实观测帧（与训练采集同样的 reset 请求：路线摘要、局面重复截断、判输线）；
2. 在 --device 上按若干批大小测前向速度（组批与前向分开计时）：fp32、bf16，显卡上另测打包注意力（fast）；
3. 一致性：以 fp32、非 fast 为准，比较 bf16 / fast 的对数概率——按 fp32 抽一个动作，算概率比 exp(logp' − logp) 的偏差，
   另记贪心动作一致率与价值差。学习端 bf16 的偏差平均约 0.2%、p99 约 1.5%（config.learner_bf16），可作对照。

    .venv/bin/python -I tools/cluster/infer_check.py --ckpt fool_ema_v24181.pt --character FOOL --device cpu --threads 1 --out out.json
结果打印并写 --out（JSON）。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ability_test import load_net  # noqa: E402
from sts2env import VecEnv  # noqa: E402
from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402


def collect(net, character: str, n_frames: int, envs: int, req_extra: dict, seed: int) -> list:
    """按策略抽样打整局（CPU 推理），每隔几帧留一帧，凑够 n_frames 个。"""
    rng = torch.Generator().manual_seed(seed)
    def req(i: int, k: int) -> dict:
        return {"mode": "run", "character": character, "ascension": 10, "seed": f"IC{seed}_{i}_{k}", "route_summary": True, **req_extra}
    frames, k = [], [0] * envs
    t0 = time.time()
    with VecEnv(envs) as env:
        obs = env.reset([req(i, 0) for i in range(envs)])
        step = 0
        while len(frames) < n_frames:
            ended = {i: o for i, o in enumerate(obs) if o.done or o.stuck or o.num_actions == 0}
            for i in ended:
                k[i] += 1
            if ended:
                for i, o in env.reset_some({i: req(i, k[i]) for i in ended}).items():
                    obs[i] = o
            b = collate_ragged(Ragged.from_obs(obs, np.full(len(obs), MODE_RUN))).to(torch.device("cpu"))
            with torch.no_grad():
                logits, _, _ = net.forward_phi(b)
            acts = torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=rng).squeeze(1).tolist()
            if step % 3 == 0:
                frames.extend(o for o in obs if o.num_actions > 0)
            obs = env.step(acts)
            step += 1
    print(f"收集 {len(frames)} 帧，用时 {time.time() - t0:.0f} 秒（{envs} 个引擎，{step} 轮）", flush=True)
    return frames[:n_frames]


def run_batches(net, frames: list, bs: int, device, amp: bool, reps: int = 1):
    """按批大小 bs 跑完全部帧，返回（每帧对数概率列表、价值、组批秒数、前向秒数）。"""
    ctx = (lambda: torch.autocast(device.type, dtype=torch.bfloat16)) if amp else contextlib.nullcontext
    logps, vals, t_col, t_fwd = [], [], 0.0, 0.0
    for _ in range(reps):
        logps, vals = [], []
        for s in range(0, len(frames), bs):
            chunk = frames[s:s + bs]
            t = time.perf_counter()
            b = collate_ragged(Ragged.from_obs(chunk, np.full(len(chunk), MODE_RUN))).to(device)
            t_col += time.perf_counter() - t
            t = time.perf_counter()
            with torch.no_grad(), ctx():
                logits, values, _ = net.forward_phi(b)
            lp = torch.log_softmax(logits.float(), -1).cpu()
            v = values.float().cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t
            for j, o in enumerate(chunk):
                logps.append(lp[j, :o.num_actions].numpy()); vals.append(float(v[j]))
    return logps, np.array(vals), t_col / reps, t_fwd / reps


def compare(ref_lp: list, ref_v: np.ndarray, lp: list, v: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ratio, agree = [], 0
    for a, b in zip(ref_lp, lp):
        p = np.exp(a); p = p / p.sum()
        act = rng.choice(len(p), p=p)
        ratio.append(abs(np.exp(b[act] - a[act]) - 1.0))
        agree += int(np.argmax(a) == np.argmax(b))
    ratio = np.array(ratio)
    return {"ratio_dev_mean": float(ratio.mean()), "ratio_dev_p99": float(np.quantile(ratio, 0.99)), "ratio_dev_max": float(ratio.max()),
            "greedy_agree": agree / len(ref_lp), "value_abs_diff_mean": float(np.abs(v - ref_v).mean()),
            "logp_abs_diff_max": float(max(np.abs(a - b).max() for a, b in zip(ref_lp, lp)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--character", default="FOOL")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batches", default="8,16,32,64")
    ap.add_argument("--req-extra", default='{"loop_cut": true, "stall_turns": 20}')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    net, blob = load_net(a.ckpt)
    frames = collect(net, a.character, a.frames, a.envs, json.loads(a.req_extra), a.seed)
    ntok = np.array([o.tok_ints.shape[0] for o in frames]); ncand = np.array([o.num_actions for o in frames])
    device = torch.device(a.device)
    net.to(device)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True     # 同采集进程（model.use_tf32）
    res = {"ckpt": a.ckpt, "version": blob.get("version"), "character": a.character, "device": a.device, "threads": a.threads,
           "frames": len(frames), "tokens_mean": float(ntok.mean()), "tokens_p95": float(np.quantile(ntok, 0.95)),
           "cands_mean": float(ncand.mean()), "speed": [], "agree": {}}
    # 打包注意力（fast）只在显卡上有：嵌套张量的注意力在 CPU 上跑不了（2026-11-28 在 torch 2.14.1 上试过，报 CUDA 错误）
    variants = [("fp32", False, False), ("bf16", True, False)]
    if device.type == "cuda":
        variants += [("fast_fp32", False, True), ("fast_bf16", True, True)]
    bss = [int(x) for x in a.batches.split(",")]
    ref = None
    for name, amp, fast in variants:
        net.fast = fast
        try:
            run_batches(net, frames[:max(bss) * 4], max(bss), device, amp)       # 预热（显卡上的内核选择、CPU 上的线程池）
        except Exception as e:      # 如 CPU 上不支持嵌套张量的注意力
            print(f"{name}：跑不了（{type(e).__name__}: {str(e)[:200]}）", flush=True)
            res.setdefault("failed", {})[name] = f"{type(e).__name__}: {str(e)[:500]}"
            continue
        for bs in bss:
            lp, v, tc, tf = run_batches(net, frames, bs, device, amp, reps=1)
            row = {"variant": name, "batch": bs, "collate_ms_per_frame": 1e3 * tc / len(frames), "forward_ms_per_frame": 1e3 * tf / len(frames),
                   "frames_per_s": len(frames) / (tc + tf)}
            res["speed"].append(row)
            print(f"{name:10s} 批 {bs:3d}：组批 {row['collate_ms_per_frame']:.3f} ms/帧，前向 {row['forward_ms_per_frame']:.3f} ms/帧，合计 {row['frames_per_s']:.0f} 帧/秒", flush=True)
            if bs == bss[-1]:
                if ref is None:
                    ref = (lp, v)
                else:
                    res["agree"][name] = compare(ref[0], ref[1], lp, v)
                    print(f"  对照 fp32：{json.dumps(res['agree'][name], ensure_ascii=False)}", flush=True)
    net.fast = False
    print(f"帧：平均 {res['tokens_mean']:.0f} 条记录（p95 {res['tokens_p95']:.0f}），平均 {res['cands_mean']:.1f} 个候选", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
