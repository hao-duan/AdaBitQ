import faiss
import sys
import struct
import numpy as np
from time import time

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

def assign_new_cluster_ids(
    centroids: np.ndarray,
    X_new: np.ndarray,
    distance_metric: str = "l2",
) -> np.ndarray:
    distance_metric = (distance_metric or "l2").lower()
    centroids = np.asarray(centroids, dtype=np.float32)
    X_new = np.asarray(X_new, dtype=np.float32)

    if centroids.ndim != 2:
        raise ValueError(f"centroids must be 2D, got shape {centroids.shape}")
    if X_new.ndim != 2:
        raise ValueError(f"X_new must be 2D, got shape {X_new.shape}")

    K, d = centroids.shape
    if X_new.shape[1] != d:
        raise ValueError(f"X_new dim {X_new.shape[1]} != centroid dim {d}")

    if distance_metric == "l2":
        q = faiss.IndexFlatL2(d)
        print("Using L2 metric")
    elif distance_metric in ("ip", "innerproduct"):
        q = faiss.IndexFlatIP(d)
        print("Using InnerProduct metric")
    else:
        raise ValueError("Unsupported distance metric. Use 'l2' or 'ip'.")

    q.add(centroids)
    if q.ntotal != K:
        raise RuntimeError(f"Failed to add centroids: ntotal={q.ntotal}, expect {K}")

    t1 = time()
    _, new_ids = q.search(X_new, 1)  # (N_new, 1), int64 by faiss
    t2 = time()
    print(f"New-vector cluster assignment time: {t2 - t1:.2f}s; K={K}; N_new={X_new.shape[0]}")

    return new_ids.astype(np.int32)


def incremental_insert(
    old_cluster_path: str,
    centroids_path: str,
    new_data_path: str,
    output_path: str,
    distance_metric: str = "l2",
) -> None:
    old_ids = read_ivecs(old_cluster_path)   # (N_old, 1) or (N_old,)
    centroids = read_fvecs(centroids_path)   # (K, d)
    X_new = read_fvecs(new_data_path)        # (N_new, d)

    if old_ids.ndim == 1:
        old_ids = old_ids.reshape(-1, 1)
    old_ids = old_ids.astype(np.int32, copy=False)

    new_ids = assign_new_cluster_ids(centroids, X_new, distance_metric)

    updated_ids = np.vstack([old_ids, new_ids]).astype(np.int32, copy=False)
    write_ivecs(output_path, updated_ids)
    print(f"[OK] Saved updated cluster IDs, total={updated_ids.shape[0]} -> {output_path}")

def incremental_insert2(
    old_cluster_path: str,
    centroids_path: str,
    new_data,
    output_path: str,
    distance_metric: str = "l2",
) -> None:
    old_ids = read_ivecs(old_cluster_path)   # (N_old, 1) or (N_old,)
    centroids = read_fvecs(centroids_path)   # (K, d)
    X_new = new_data

    if old_ids.ndim == 1:
        old_ids = old_ids.reshape(-1, 1)
    old_ids = old_ids.astype(np.int32, copy=False)

    new_ids = assign_new_cluster_ids(centroids, X_new, distance_metric)

    updated_ids = np.vstack([old_ids, new_ids]).astype(np.int32, copy=False)
    write_ivecs(output_path, updated_ids)
    print(f"[OK] Saved updated cluster IDs, total={updated_ids.shape[0]} -> {output_path}")

# =========================
# CLI entry (same style as file-1)
# =========================
def main():
    import sys
    if len(sys.argv) not in (5, 6):
        print(f"Usage: {sys.argv[0]} <old_cluster_ids.ivecs> <centroids.fvecs> <new_data.fvecs> <output_cluster_ids.ivecs> [l2|ip]")
        sys.exit(1)

    old_cluster_path = sys.argv[1]
    centroids_path = sys.argv[2]
    new_data_path = sys.argv[3]
    output_path = sys.argv[4]
    distance_metric = sys.argv[5] if len(sys.argv) == 6 else "l2"

    incremental_insert(
        old_cluster_path=old_cluster_path,
        centroids_path=centroids_path,
        new_data_path=new_data_path,
        output_path=output_path,
        distance_metric=distance_metric,
    )


if __name__ == "__main__":
    main()