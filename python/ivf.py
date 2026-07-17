import faiss
from time import time
import numpy as np
import struct

def read_ivecs(filename):
    print(f"Reading File - {filename}")
    a = np.fromfile(filename, dtype="int32")
    d = a[0]
    print(f"\t{filename} readed")
    return a.reshape(-1, d + 1)[:, 1:]


def read_fvecs(filename):
    return read_ivecs(filename).view("float32")


def write_ivecs(filename, m):
    print(f"Writing File - {filename}")
    n, d = m.shape
    myimt = "i" * d
    with open(filename, "wb") as f:
        for i in range(n):
            f.write(struct.pack("i", d))
            bin = struct.pack(myimt, *m[i])
            f.write(bin)
    print(f"\t{filename} wrote")


def write_fvecs(filename, m):
    m = m.astype("float32")
    write_ivecs(filename, m.view("int32"))


def read_ibin(filename):
    n, d = np.fromfile(filename, count=2, dtype="int32")
    a = np.fromfile(filename, dtype="int32")
    print(f"\t{filename} readed")
    return a[2:].reshape(n, d)


def read_fbin(filename):
    return read_ibin(filename).view("float32")


def write_sampled_data(filename, m, num_sampled, seed=42):
    num_points = m.shape[0]
    d = m.shape[1]
    m = m.view("int32")

    np.random.seed(seed)
    sequence = np.random.permutation(num_points)

    with open(filename, "wb") as f:
        for i in range(num_sampled):
            f.write(struct.pack("i", d))
            bin = struct.pack(f"{d}i", *m[sequence[i]])
            f.write(bin)

def cluster(data_path: str,
            K: int,
            centroids_path: str,
            cluster_id_path: str,
            distance_metric: str = "l2"):
    distance_metric = (distance_metric or "l2").lower()
    if distance_metric == "l2":
        metric = faiss.METRIC_L2
        print("Using L2 metric")
    elif distance_metric in ("ip", "innerproduct"):
        metric = faiss.METRIC_INNER_PRODUCT
        print("Using InnerProduct metric")
    else:
        raise ValueError("Unsupported distance metric. Use 'l2' or 'ip'.")

    X = read_fvecs(data_path)
    dim = X.shape[1]

    t1 = time()
    index = faiss.index_factory(dim, f"IVF{K},Flat", metric)
    index.verbose = True
    index.train(X)
    t2 = time()
    print(f"Time for training ivf {t2 - t1} secs")

    centroids = index.quantizer.reconstruct_n(0, index.nlist)
    _, cluster_id = index.quantizer.search(X, 1)

    write_ivecs(cluster_id_path, cluster_id)
    write_fvecs(centroids_path, centroids)

def main():
    import sys
    if len(sys.argv) not in (5, 6):
        print(f"Usage: {sys.argv[0]} <data.fvecs> <K> <centroids.fvecs> <cluster_ids.ivecs> [l2|ip]")
        sys.exit(1)

    data_path = sys.argv[1]
    K = int(sys.argv[2])
    centroids_path = sys.argv[3]
    cluster_id_path = sys.argv[4]
    distance_metric = sys.argv[5] if len(sys.argv) == 6 else "l2"

    cluster(data_path, K, centroids_path, cluster_id_path, distance_metric)

if __name__ == "__main__":
    main()
