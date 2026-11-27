"""Fashion-MNIST 원본 데이터(.gz 4개)를 data/fashion/ 에 내려받는다.

출처: https://github.com/zalandoresearch/fashion-mnist (MIT License)
usage: python download_data.py
"""
import os
import urllib.request

BASE = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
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
