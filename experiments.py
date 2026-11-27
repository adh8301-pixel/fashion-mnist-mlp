"""단계별 실험 실행기.

각 단계(E1~E6)는 이전 단계의 결정(decisions.json)을 읽어 다음 실험을 구성한다.
=> "실험 결과 -> 결정 -> 다음 실험" 연결이 코드로 추적된다.

usage: python experiments.py E1   (결과: results/E1.jsonl)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from fm_lib import ROOT, Config, load_split, save_result, train  # noqa: E402

N_WORKERS = 2
DECISIONS = os.path.join(ROOT, "results", "decisions.json")
_DATA = None


def decisions() -> dict:
    if os.path.exists(DECISIONS):
        with open(DECISIONS, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _worker(args):
    global _DATA
    stage, cfg = args
    if _DATA is None:
        _DATA = load_split()
    _, hist = train(cfg, _DATA)
    save_result(os.path.join(ROOT, "results", f"{stage}.jsonl"), cfg, hist)
    s = hist["summary"]
    print(f"{stage} {cfg.name:40s} best={s['best_val']:.4f}@{s['best_epoch']} "
          f"final={s['final_val']:.4f} gap={s['gap']:+.4f} {hist['time_sec']:.0f}s", flush=True)


def stage_configs(stage: str) -> list[Config]:
    d = decisions()
    seeds = [0, 1]
    cfgs: list[Config] = []

    if stage == "E1":  # 6.2 활성화 함수 x 가중치 초기값 (5층 MLP, SGD)
        base = Config(hidden=[256] * 4, optimizer="sgd", lr=0.01, epochs=15)
        for act, init in [("sigmoid", 0.01), ("sigmoid", "xavier"),
                          ("relu", 0.01), ("relu", "xavier"), ("relu", "he")]:
            for s in seeds:
                cfgs.append(replace(base, name=f"{act}-{init}-s{s}", activation=act, init=init, seed=s))

    elif stage == "E2":  # 6.1 옵티마이저 비교 (옵티마이저별 lr 3개씩 공정 튜닝)
        base = Config(hidden=[256] * 4, activation=d["activation"], init=d["init"], epochs=20)
        grid = {"sgd": [0.01, 0.03, 0.1], "momentum": [0.003, 0.01, 0.03],
                "adagrad": [0.003, 0.01, 0.03], "adam": [3e-4, 1e-3, 3e-3]}
        for opt, lrs in grid.items():
            for lr in lrs:
                for s in seeds:
                    cfgs.append(replace(base, name=f"{opt}-lr{lr}-s{s}", optimizer=opt, lr=lr, seed=s))

    elif stage == "E3":  # 6.3 Batch Norm: 깊이별 효과 + 학습률 민감도
        base = Config(activation=d["activation"], init=d["init"], optimizer=d["optimizer"],
                      lr=d["lr"], epochs=20)
        for depth in [2, 3, 4, 5]:
            for bn in [False, True]:
                for s in seeds:
                    cfgs.append(replace(base, name=f"depth{depth}-bn{int(bn)}-s{s}",
                                        hidden=[256] * depth, batchnorm=bn, seed=s))
        for lr_mult in [0.1, 10.0]:  # 최적 lr의 1/10, 10배
            for bn in [False, True]:
                cfgs.append(replace(base, name=f"lrx{lr_mult}-bn{int(bn)}-s0", hidden=[256] * 4,
                                    lr=d["lr"] * lr_mult, batchnorm=bn, seed=0))

    elif stage == "E4":  # 구조: 깊이 x 너비 (BN 적용, 정규화 없음)
        base = Config(activation=d["activation"], init=d["init"], optimizer=d["optimizer"],
                      lr=d["lr"], batchnorm=d["batchnorm"], epochs=15)
        archs = [[w] * k for w in (128, 256, 512) for k in (1, 2, 3, 4, 5)]
        archs += [[1024], [1024, 1024], [512, 256, 128], [1024, 512, 256]]
        for h in archs:
            cfgs.append(replace(base, name="h" + "-".join(map(str, h)), hidden=h, seed=0))

    elif stage == "E5":  # 6.4 정규화: 과적합 억제
        base = Config(activation=d["activation"], init=d["init"], optimizer=d["optimizer"],
                      lr=d["lr"], batchnorm=d["batchnorm"], hidden=d["hidden"], epochs=25)
        variants = [("none", 0, 0)]
        variants += [(f"wd{w}", w, 0) for w in (1e-4, 1e-3)]
        variants += [(f"do{p}", 0, p) for p in (0.1, 0.3, 0.5)]
        variants += [("wd1e-4+do0.2", 1e-4, 0.2)]
        for name, wd, p in variants:
            cfgs.append(replace(base, name=name, weight_decay=wd, dropout=p, seed=0))

    elif stage == "E6":  # 6.5 Randomized Search (E2~E5로 좁힌 범위)
        sp = d["search_space"]
        rng = np.random.default_rng(2026)
        for i in range(sp["n_trials"]):
            hidden = sp["hidden"][int(rng.integers(len(sp["hidden"])))]
            opt = str(rng.choice(sp["optimizer"]))
            lr = float(10 ** rng.uniform(*sp["log10_lr"][opt]))
            wd = float(10 ** rng.uniform(*sp["log10_wd"]))
            p = float(rng.uniform(*sp["dropout"]))
            cfgs.append(Config(name=f"t{i:02d}", hidden=hidden, activation=d["activation"],
                               init=d["init"], optimizer=opt, lr=lr,
                               batchnorm=d["batchnorm"], weight_decay=wd, dropout=round(p, 3),
                               epochs=sp["epochs"], seed=100 + i))

    elif stage == "E7":  # 상위 후보 재학습 (다중 seed, 긴 epoch)
        for c in d["finalists"]:
            for s in [0, 1, 2]:
                cfgs.append(Config(**{**c, "name": f"{c['name']}-s{s}", "seed": s, "epochs": 30}))
    else:
        raise ValueError(stage)
    return cfgs


if __name__ == "__main__":
    stage = sys.argv[1]
    out = os.path.join(ROOT, "results", f"{stage}.jsonl")
    if os.path.exists(out):
        os.remove(out)
    cfgs = stage_configs(stage)
    print(f"{stage}: {len(cfgs)} runs", flush=True)
    with Pool(N_WORKERS) as pool:
        pool.map(_worker, [(stage, c) for c in cfgs], chunksize=1)
    print(f"{stage} DONE", flush=True)
