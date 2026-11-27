"""최종 모델 학습 및 제출 파일 생성.

1) decisions.json의 최종 설정(final)을 읽음
2) train 60k 전체로 재학습 (epoch 수는 E7 검증에서 정한 값으로 고정 -> test 미사용)
3) network_Team{N}.pkl 저장 (pickle protocol 4: 구버전 파이썬 호환)
4) test 10k로 단 1회 평가 -> results/final.json, 혼동행렬 그림

usage: python train_final.py --team 6
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

from fm_lib import ROOT, Config, load_split, train

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "results", "decisions.json"), encoding="utf-8") as f:
        final = json.load(f)["final"]
    cfg = Config(**{**final, "name": "final", "seed": args.seed})
    print("final config:", cfg)

    data = load_split(full_train=True)
    net, hist = train(cfg, data, verbose=True)  # val 없음: epoch 수는 E7에서 고정

    # 학습 중 레이어에 남은 캐시(입력, 기울기, BN 중간값, dropout 마스크)는 추론에 불필요 -> 비워서
    # pkl 용량 축소 (69MB -> 12MB). 객체 속성만 비우고 클래스는 그대로라 원본 common/으로 로드됨
    for layer in net.layers.values():
        for attr in ("x", "dW", "db", "dgamma", "dbeta", "xc", "xn", "std", "mask"):
            if hasattr(layer, attr):
                setattr(layer, attr, None)
    net.last_layer.y = net.last_layer.t = None
    out = os.path.join(ROOT, f"network_Team{args.team}.pkl")
    with open(out, "wb") as f:
        pickle.dump(net, f, protocol=4)

    # ---- test: 단 1회 평가 ----
    pred = np.concatenate([net.predict(data["x_te"][i:i + 2000], train_flg=False).argmax(1)
                           for i in range(0, 10000, 2000)])
    y = data["y_te"]
    acc = float((pred == y).mean())
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    per_class = (cm.diagonal() / cm.sum(1)).round(4).tolist()
    res = {"config": final, "test_acc": acc, "per_class_acc": dict(zip(CLASSES, per_class)),
           "train_acc_last": hist["train_acc"][-1], "time_sec": hist["time_sec"]}
    with open(os.path.join(ROOT, "results", "final.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="w" if cm[i, j] > cm.max() / 2 else "k")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Final model on test set (acc={acc*100:.2f}%)")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "final_confusion.png"), dpi=150)


if __name__ == "__main__":
    main()
