"""최종 모델 학습 및 제출 파일 생성.

1) results/decisions.json의 최종 설정(final)을 읽음
2) 학습 데이터 60k 전체로 재학습 (epoch 수는 E7 validation 결과로 정한 25로 고정)
3) network_Team{N}.pkl 저장 (pickle protocol 4: 구버전 파이썬 호환)
4) 학습 기록을 results/final_train.json에 저장

테스트 데이터(t10k)는 과제 규정에 따라 불러오지 않는다.

usage: python train_final.py --team 6
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

from fm_lib import ROOT, Config, load_split, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "results", "decisions.json"), encoding="utf-8") as f:
        final = json.load(f)["final"]
    cfg = Config(**{**final, "name": "final", "seed": args.seed})
    print("final config:", cfg)

    data = load_split(full_train=True)          # 학습 데이터 60k만 사용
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
    print("saved:", out)

    res = {"config": final, "train_acc_last": hist["train_acc"][-1],
           "train_acc_curve": hist["train_acc"], "time_sec": hist["time_sec"]}
    with open(os.path.join(ROOT, "results", "final_train.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
