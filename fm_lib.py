"""Fashion-MNIST 팀플 공통 라이브러리.

- 교재(밑바닥부터 시작하는 딥러닝) common/ 모듈만 사용 (4~6장 범위)
- 데이터: train 60k -> train 50k / val 10k (계층 추출, seed 고정). test 10k는 최종 평가 때만 사용.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from common.multi_layer_net_extend import MultiLayerNetExtend  # noqa: E402
from common.optimizer import SGD, AdaGrad, Adam, Momentum  # noqa: E402
from utils import mnist_reader  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "fashion")
SPLIT_SEED = 42
VAL_SIZE = 10_000

OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "adagrad": AdaGrad, "adam": Adam}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_split(full_train: bool = False) -> dict[str, np.ndarray]:
    """train/val (또는 full train)와 test를 반환. 픽셀은 /255 정규화, 784차원 flatten."""
    x, y = mnist_reader.load_mnist(DATA_DIR, kind="train")
    x_te, y_te = mnist_reader.load_mnist(DATA_DIR, kind="t10k")
    x = x.astype(np.float64) / 255.0
    x_te = x_te.astype(np.float64) / 255.0
    y, y_te = y.astype(np.int64), y_te.astype(np.int64)

    if full_train:
        return {"x_tr": x, "y_tr": y, "x_te": x_te, "y_te": y_te}

    # 계층 추출: 클래스별로 val 1000장씩
    rng = np.random.default_rng(SPLIT_SEED)
    val_idx = []
    per_class = VAL_SIZE // 10
    for c in range(10):
        idx = np.where(y == c)[0]
        val_idx.append(rng.choice(idx, per_class, replace=False))
    val_idx = np.concatenate(val_idx)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False
    return {
        "x_tr": x[mask], "y_tr": y[mask],
        "x_val": x[val_idx], "y_val": y[val_idx],
        "x_te": x_te, "y_te": y_te,
    }


# ----------------------------------------------------------------------------
# Config / training
# ----------------------------------------------------------------------------
@dataclass
class Config:
    name: str = "run"
    hidden: list[int] = field(default_factory=lambda: [256, 256])
    activation: str = "relu"
    init: Any = "he"             # 0.01 / 'xavier' / 'he'
    optimizer: str = "adam"
    lr: float = 1e-3
    batchnorm: bool = False
    dropout: float = 0.0         # 0이면 미사용
    weight_decay: float = 0.0
    batch_size: int = 100
    epochs: int = 20
    seed: int = 0
    train_subset: int | None = None  # 빠른 탐색용 학습 데이터 축소


def build_network(cfg: Config) -> MultiLayerNetExtend:
    return MultiLayerNetExtend(
        input_size=784, hidden_size_list=list(cfg.hidden), output_size=10,
        activation=cfg.activation, weight_init_std=cfg.init,
        weight_decay_lambda=cfg.weight_decay,
        use_dropout=cfg.dropout > 0, dropout_ration=cfg.dropout,
        use_batchnorm=cfg.batchnorm,
    )


def _acc(net: MultiLayerNetExtend, x: np.ndarray, y: np.ndarray, bs: int = 2000) -> float:
    correct = 0
    for i in range(0, len(x), bs):
        p = net.predict(x[i:i + bs], train_flg=False)
        correct += int((p.argmax(1) == y[i:i + bs]).sum())
    return correct / len(x)


def _loss(net: MultiLayerNetExtend, x: np.ndarray, y: np.ndarray, n: int = 5000) -> float:
    return float(net.loss(x[:n], y[:n], train_flg=False))


def train(cfg: Config, data: dict[str, np.ndarray], keep_best: bool = False,
          x_eval: np.ndarray | None = None, y_eval: np.ndarray | None = None,
          verbose: bool = False) -> tuple[MultiLayerNetExtend, dict]:
    """cfg대로 학습. 매 epoch train/val 정확도 기록.

    x_eval/y_eval 미지정 시 data['x_val']로 평가 (full-train 재학습 시엔 None 허용).
    """
    np.random.seed(cfg.seed)  # 교재 코드는 np.random 전역 RNG 사용 (초기화, dropout)
    rng = np.random.default_rng(cfg.seed)

    x_tr, y_tr = data["x_tr"], data["y_tr"]
    if cfg.train_subset:
        sel = rng.choice(len(x_tr), cfg.train_subset, replace=False)
        x_tr, y_tr = x_tr[sel], y_tr[sel]
    if x_eval is None and "x_val" in data:
        x_eval, y_eval = data["x_val"], data["y_val"]

    net = build_network(cfg)
    opt = OPTIMIZERS[cfg.optimizer](lr=cfg.lr)
    n = len(x_tr)
    hist = {"epoch": [], "train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best = (-1.0, 0, None)
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        perm = rng.permutation(n)
        for i in range(0, n - cfg.batch_size + 1, cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            grads = net.gradient(x_tr[b], y_tr[b])
            opt.update(net.params, grads)
        # 발산 감지
        tr_loss = _loss(net, x_tr, y_tr)
        if not np.isfinite(tr_loss):
            hist["diverged"] = True
            break
        hist["epoch"].append(ep)
        hist["train_acc"].append(_acc(net, x_tr[:10000], y_tr[:10000]))
        hist["train_loss"].append(tr_loss)
        if x_eval is not None:
            va = _acc(net, x_eval, y_eval)
            hist["val_acc"].append(va)
            hist["val_loss"].append(_loss(net, x_eval, y_eval))
            if keep_best and va > best[0]:
                best = (va, ep, copy.deepcopy(net))
        if verbose:
            print(f"[{cfg.name}] ep{ep:3d} tr={hist['train_acc'][-1]:.4f} "
                  f"va={hist['val_acc'][-1] if hist['val_acc'] else float('nan'):.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    hist["time_sec"] = time.time() - t0
    va = hist["val_acc"]
    hist["summary"] = {
        "best_val": max(va) if va else float("nan"),
        "best_epoch": int(np.argmax(va)) + 1 if va else -1,
        "final_val": va[-1] if va else float("nan"),
        "final_train": hist["train_acc"][-1] if hist["train_acc"] else float("nan"),
        "gap": (hist["train_acc"][-1] - va[-1]) if va else float("nan"),
    }
    if keep_best and best[2] is not None:
        net = best[2]
    return net, hist


def save_result(path: str, cfg: Config, hist: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"cfg": asdict(cfg), "hist": hist}) + "\n")
