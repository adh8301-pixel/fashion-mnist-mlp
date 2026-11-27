"""단계별 결과 요약표(csv)와 그래프(png) 생성. usage: python analyze.py E1 [E2 ...]"""
from __future__ import annotations

import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def load(stage: str) -> list[dict]:
    with open(os.path.join(RES, f"{stage}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def group_name(name: str) -> str:
    return re.sub(r"-s\d+$", "", name)


def summarize(stage: str) -> pd.DataFrame:
    rows = []
    for r in load(stage):
        c, s = r["cfg"], r["hist"]["summary"]
        rows.append({"group": group_name(c["name"]), "seed": c["seed"], **{k: c[k] for k in (
            "hidden", "optimizer", "lr", "batchnorm", "dropout", "weight_decay")},
            **s, "time_sec": r["hist"]["time_sec"]})
    df = pd.DataFrame(rows)
    df["hidden"] = df["hidden"].astype(str)
    agg = (df.groupby("group")
             .agg(n=("seed", "count"), best_val_mean=("best_val", "mean"), best_val_std=("best_val", "std"),
                  final_val_mean=("final_val", "mean"), gap_mean=("gap", "mean"),
                  best_epoch=("best_epoch", "mean"), time_sec=("time_sec", "mean"),
                  hidden=("hidden", "first"), lr=("lr", "first"), optimizer=("optimizer", "first"),
                  batchnorm=("batchnorm", "first"), dropout=("dropout", "first"),
                  weight_decay=("weight_decay", "first"))
             .sort_values("best_val_mean", ascending=False))
    agg.round(4).to_csv(os.path.join(RES, f"{stage}_summary.csv"))
    return agg


def plot_curves(stage: str, groups: list[str] | None = None, key: str = "val_acc",
                title: str = "", fname: str | None = None, ylim=None, train_too: bool = False) -> None:
    runs = load(stage)
    by = {}
    for r in runs:
        g = group_name(r["cfg"]["name"])
        if groups is None or g in groups:
            by.setdefault(g, []).append(r["hist"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (g, hs) in enumerate(sorted(by.items())):
        color = plt.cm.tab10(i % 10)
        for j, h in enumerate(hs):
            ax.plot(h["epoch"], h[key], color=color, alpha=0.9 if j == 0 else 0.35,
                    label=g if j == 0 else None)
            if train_too:
                ax.plot(h["epoch"], h["train_acc"], color=color, ls="--", alpha=0.6 if j == 0 else 0.25)
    ax.set_xlabel("epoch"); ax.set_ylabel(key + (" (dashed: train)" if train_too else ""))
    ax.set_title(title or stage); ax.grid(alpha=0.3)
    if ylim: ax.set_ylim(*ylim)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname or f"{stage}_{key}.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for st in sys.argv[1:]:
        print(st); print(summarize(st).round(4).to_string()); print()
