"""제출 pkl 검증: 새 프로세스에서 교재 common/ 만으로 로드되는지, 정확도가 재현되는지 확인.

usage: python check_submission.py network_Team6.pkl
"""
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from utils import mnist_reader  # noqa: E402

path = sys.argv[1]
with open(path, "rb") as f:
    net = pickle.load(f)  # common.multi_layer_net_extend.MultiLayerNetExtend 가 import 가능해야 함
print(type(net), "hidden:", net.hidden_size_list, "BN:", net.use_batchnorm, "dropout:", net.use_dropout)

x, t = mnist_reader.load_mnist(os.path.join(ROOT, "data", "fashion"), kind="t10k")
x = x.astype(np.float64) / 255.0
# 대회용 200장 상황 모사: 무작위 200장 여러 번 → 정확도 분포
rng = np.random.default_rng(0)
accs = [net.accuracy(x[i], t[i]) for i in (rng.choice(len(x), 200, replace=False) for _ in range(200))]
print(f"200-sample acc: mean={np.mean(accs):.4f}, std={np.std(accs):.4f}, min={np.min(accs):.3f}, max={np.max(accs):.3f}")
