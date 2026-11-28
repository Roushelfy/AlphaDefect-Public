"""从发布的权重（weights/ 的 release 资产）建一个可续训的运行目录（集群上机，2026-11-28）。

发布的文件是导出格式（weights/scripts/export_checkpoint.py）：有 state、config、version、total_steps，没有 progress 与优化器状态；
train.py 续训时直接读 blob["progress"]、blob["total_steps"]，所以不能把发布文件原样放成 latest.pt。这里：
  - <run-dir>/train_config.json：发布文件里存的训练配置（训练末期的值），按 --set 改，run_dir 换成 --run-dir；去掉 TrainConfig 不认识的键；
  - <run-dir>/latest.pt：state（发布的权重，通常是滑动平均那份）、version、total_steps，progress 取配置的 progress_init，
    content_names / vocab_n / obs_format / catalog_version 原样带上（换游戏版本时内容先验按特征名对齐、新词表 ID 清零，见 train.py）。
    不带优化器状态：train.py 会重建优化器并用 opt_warmup 版把学习率从一成升上去；不带 ema：滑动平均从当前参数起。
只写配置（不写检查点）用 --config-only，给基准测试、零样本评测用。

    .venv/bin/python -I tools/cluster/init_run.py --weights fool_ema_v24181.pt --run-dir RUN \\
        --set actors=8 --set envs_per_actor=32 --set '"bridge_port"=47321'
--set 的值按 JSON 解析（解析不了就当字符串）；键名同 TrainConfig 字段，model.xxx 改模型配置（一般不要改，要与权重一致）。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

import torch  # noqa: E402

from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig  # noqa: E402

# 与机器、部署相关的键：发布文件里是原训练机的值，这里清掉，由 --set 或 tools/cluster/ 的脚本给
MACHINE_KEYS = ("run_dir", "bridge_port", "bridge_bind", "bridge_token_file", "bridge_addr_file", "bridge_advertise",
                "combat_anchor_ckpt", "chain_problems", "search_kl_dir", "search_collect_dll", "co_init", "wp_init", "bv_model")


def parse_set(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        k = k.strip().strip('"')
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="发布的权重文件（如 fool_ema_v24181.pt）")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--set", action="append", default=[], help="改配置：键=JSON 值，可重复")
    ap.add_argument("--config-only", action="store_true", help="只写 train_config.json，不写 latest.pt")
    ap.add_argument("--config-name", default="train_config.json")
    ap.add_argument("--force", action="store_true", help="运行目录已有 latest.pt 时覆盖（默认拒绝，免得盖掉训练进度）")
    a = ap.parse_args()
    blob = torch.load(a.weights, map_location="cpu", weights_only=False)
    if "state" not in blob or "config" not in blob:
        raise SystemExit("不是导出格式的权重文件（要有 state 与 config）")
    run = Path(a.run_dir).resolve(); run.mkdir(parents=True, exist_ok=True)
    known = {f.name for f in dataclasses.fields(TrainConfig)}
    known_m = {f.name for f in dataclasses.fields(ModelConfig)}
    raw = dict(blob["config"])
    dropped = sorted(k for k in raw if k not in known and k != "model")
    cfg = {k: v for k, v in raw.items() if k in known}
    cfg["model"] = {k: v for k, v in (raw.get("model") or {}).items() if k in known_m}
    dropped += sorted("model." + k for k in (raw.get("model") or {}) if k not in known_m)
    for k in MACHINE_KEYS:
        if k in cfg:
            cfg[k] = TrainConfig.__dataclass_fields__[k].default
    if not cfg.get("character") and blob.get("character"):
        cfg["character"] = blob["character"]
    for k, v in parse_set(a.set).items():
        if k.startswith("model."):
            if k[6:] not in known_m:
                raise SystemExit(f"未知的模型配置项 {k}")
            cfg["model"][k[6:]] = v
        else:
            if k not in known:
                raise SystemExit(f"未知的配置项 {k}")
            cfg[k] = v
    cfg["run_dir"] = str(run)
    out_cfg = run / a.config_name
    out_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    TrainConfig.from_args(["--config", str(out_cfg)])      # 能被训练端正常读回来
    print(f"配置：{out_cfg}（取自 {Path(a.weights).name} 第 {blob.get('version')} 版的训练配置；去掉不认识的键 {dropped or '无'}）")
    if a.config_only:
        return
    ck = run / "latest.pt"
    if ck.exists() and not a.force:
        raise SystemExit(f"{ck} 已存在（训练进度），不覆盖；确需重建加 --force")
    out = {"state": blob["state"], "config": cfg, "version": int(blob["version"]), "progress": float(cfg.get("progress_init", 0.0)),
           "total_steps": int(blob.get("total_steps") or 0), "phi_steps": 0}
    for k in ("content_names", "vocab_n", "obs_format", "catalog_version", "character"):
        if blob.get(k) is not None:
            out[k] = blob[k]
    out["init_from"] = {"file": str(Path(a.weights).resolve()), "export": blob.get("export", {}).get("name")}
    tmp = ck.with_suffix(".tmp")
    torch.save(out, tmp); tmp.replace(ck)
    print(f"检查点：{ck}（版本 {out['version']}，已用 {out['total_steps']:,} 步，progress {out['progress']}；不带优化器状态，续训时学习率预热 "
          f"{cfg.get('opt_warmup', 50)} 版）")


if __name__ == "__main__":
    main()
