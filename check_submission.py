"""제출 pkl 검증: 새 프로세스에서 교재 common/ 만으로 로드되고 예측이 되는지 확인.

테스트 데이터(t10k)는 불러오지 않는다. 대신
  - 학습 데이터 일부로 예측이 정상 동작하는지(정확도가 높게 나오는지) 확인하고,
  - 교수님이 배포한 대회용 예시 파일(test_data.pkl)을 주면 그 형식 그대로 넣어 정확도를 계산한다.
    이때 입력 픽셀 범위(0~1인지 0~255인지)를 출력하므로, 우리 모델의 /255 정규화와 맞는지 확인할 수 있다.

usage: python check_submission.py network_Team6.pkl [test_data.pkl]
"""
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from utils import mnist_reader  # noqa: E402


def load_xy(obj):
    """대회 예시 파일에서 (x, t)를 꺼낸다. (x, t) 튜플/리스트 또는 dict 형식을 지원."""
    if isinstance(obj, (tuple, list)) and len(obj) == 2:
        return np.asarray(obj[0]), np.asarray(obj[1])
    if isinstance(obj, dict):
        xk = next(k for k in obj if str(k).lower().startswith("x"))
        tk = next(k for k in obj if str(k).lower().startswith(("t", "y", "label")))
        return np.asarray(obj[xk]), np.asarray(obj[tk])
    raise ValueError(f"알 수 없는 형식: {type(obj)} -> 파일 구조를 직접 확인하세요")


net_path = sys.argv[1]
with open(net_path, "rb") as f:
    net = pickle.load(f)  # common.multi_layer_net_extend.MultiLayerNetExtend 가 import 가능해야 함
print(type(net), "hidden:", net.hidden_size_list, "BN:", net.use_batchnorm, "dropout:", net.use_dropout)
print("numpy", np.__version__)

# 1) 동작 확인: 학습 데이터 앞 2000장 (학습에 쓴 데이터라 정확도는 높게 나오는 게 정상)
x, t = mnist_reader.load_mnist(os.path.join(ROOT, "data", "fashion"), kind="train")
x = x[:2000].astype(np.float64) / 255.0
print(f"sanity (train 2000장) acc = {net.accuracy(x, t[:2000]):.4f}")

# 2) 교수님 배포 예시 파일이 있으면 그 형식 그대로 평가
if len(sys.argv) > 2:
    with open(sys.argv[2], "rb") as f:
        xs, ts = load_xy(pickle.load(f))
    print(f"sample file: x {xs.shape} {xs.dtype}, 값 범위 {xs.min()}~{xs.max()}")
    if xs.max() > 1.0:
        print("주의: 입력이 0~255 범위입니다. 우리 모델은 /255 정규화된 입력으로 학습했습니다.")
    print(f"sample file acc = {net.accuracy(xs.reshape(len(xs), -1), ts):.4f}")
