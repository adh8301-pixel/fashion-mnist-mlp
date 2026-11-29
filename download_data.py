"""Fashion-MNIST 학습 데이터(.gz 2개)를 data/fashion/ 에 내려받는다.

테스트 데이터(t10k)는 과제 규정에 따라 사용하지 않으므로 받지 않는다.

출처: https://github.com/zalandoresearch/fashion-mnist (MIT License)
usage: python download_data.py
"""
import os
import urllib.request

BASE = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fashion")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in FILES:
        dst = os.path.join(OUT, f)
        if os.path.exists(dst):
            print("skip", f)
            continue
        print("download", f)
        urllib.request.urlretrieve(BASE + f, dst)
    print("done ->", OUT)
