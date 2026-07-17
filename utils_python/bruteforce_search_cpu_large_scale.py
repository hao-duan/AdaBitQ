import sys
sys.path.append('./utils')

import os
import time
import gc
import numpy as np
from tqdm import tqdm

from sklearn.neighbors import NearestNeighbors as NearestNeighbors_CPU

from data_rw import read_fvecs, read_bvecs, save_ivecs


def process_search_cpu_batched(
    dataset_name,
    base_path,
    query_path,
    groundtruth_path,
    topk=100,
    query_batch_size=100,
    metric="euclidean",
    n_jobs=-1,
):
    """
    Pure CPU exact nearest neighbor search with query batching.

    Parameters
    ----------
    dataset_name : str
        Dataset name.
    base_path : str
        Path to base vectors.
    query_path : str
        Path to query vectors.
    groundtruth_path : str
        Output path of groundtruth .ivecs.
    topk : int
        Number of nearest neighbors to retrieve.
    query_batch_size : int
        Number of queries processed per batch.
    metric : str
        Distance metric. Usually "euclidean".
    n_jobs : int
        Number of CPU threads used by sklearn.
        -1 means using all available CPU cores.
    """

    print("=" * 80)
    print("Pure CPU groundtruth search")
    print("=" * 80)

    print(f"Dataset: {dataset_name}")
    print(f"Base path: {base_path}")
    print(f"Query path: {query_path}")
    print(f"Groundtruth output path: {groundtruth_path}")
    print(f"topk: {topk}")
    print(f"query_batch_size: {query_batch_size}")
    print(f"metric: {metric}")
    print(f"n_jobs: {n_jobs}")
    print("=" * 80)

    print("Reading base and query data...")

    if base_path.endswith(".bvecs"):
        base_vectors = read_bvecs(base_path, None).astype(np.float32, copy=False)
    else:
        base_vectors = read_fvecs(base_path, None).astype(np.float32, copy=False)

    if query_path.endswith(".bvecs"):
        query_vectors = read_bvecs(query_path, None).astype(np.float32, copy=False)
    else:
        query_vectors = read_fvecs(query_path, None).astype(np.float32, copy=False)

    print("Data loading complete")
    print(f"Base shape: {base_vectors.shape}")
    print(f"Query shape: {query_vectors.shape}")
    print(f"Base dtype: {base_vectors.dtype}")
    print(f"Query dtype: {query_vectors.dtype}")
    print(f"Base memory: {base_vectors.nbytes / 1024 ** 3:.2f} GB")
    print(f"Query memory: {query_vectors.nbytes / 1024 ** 3:.2f} GB")

    if base_vectors.ndim != 2 or query_vectors.ndim != 2:
        raise ValueError(
            f"base/query must be 2D arrays, got base ndim={base_vectors.ndim}, "
            f"query ndim={query_vectors.ndim}"
        )

    if base_vectors.shape[1] != query_vectors.shape[1]:
        raise ValueError(
            f"Dimension mismatch: base dim={base_vectors.shape[1]}, "
            f"query dim={query_vectors.shape[1]}"
        )

    if topk > base_vectors.shape[0]:
        raise ValueError(
            f"topk={topk} is larger than base size={base_vectors.shape[0]}"
        )

    print("=" * 80)
    print("Building CPU brute-force NearestNeighbors...")
    print("=" * 80)

    nn = NearestNeighbors_CPU(
        n_neighbors=topk,
        algorithm="brute",
        metric=metric,
        n_jobs=n_jobs,
    )

    t_fit_start = time.time()
    nn.fit(base_vectors)
    t_fit_end = time.time()

    print(f"CPU NearestNeighbors build complete, elapsed: {t_fit_end - t_fit_start:.2f} seconds")

    nq = query_vectors.shape[0]
    all_indices = np.empty((nq, topk), dtype=np.int32)

    print("=" * 80)
    print("Starting batched exact nearest-neighbor search...")
    print("=" * 80)

    t_search_start = time.time()

    for q_start in tqdm(range(0, nq, query_batch_size), desc="Searching query batches"):
        q_end = min(q_start + query_batch_size, nq)

        query_batch = query_vectors[q_start:q_end]

        _, indices = nn.kneighbors(query_batch, return_distance=True)

        all_indices[q_start:q_end] = indices.astype(np.int32, copy=False)

        del query_batch
        del indices
        gc.collect()

    t_search_end = time.time()

    search_time = t_search_end - t_search_start

    print("=" * 80)
    print("Search complete")
    print(f"Total search time: {search_time:.2f} seconds")
    print(f"Average search time per query: {search_time / nq:.6f} seconds")
    print("=" * 80)

    print("Saving groundtruth ivecs...")

    os.makedirs(os.path.dirname(groundtruth_path), exist_ok=True)
    save_ivecs(all_indices, groundtruth_path)

    print(f"Save complete: {groundtruth_path}")

    del base_vectors
    del query_vectors
    del all_indices
    del nn
    gc.collect()

    print("All done")


if __name__ == "__main__":
    root_dir = "../data"
    dataset_name = "yandex_deep"

    root_dataset_dir = os.path.join(root_dir, dataset_name)

    base_path = os.path.join(
        root_dataset_dir,
        f"{dataset_name}_base.fvecs"
    )

    query_path = os.path.join(
        root_dataset_dir,
        f"{dataset_name}_query.fvecs"
    )

    groundtruth_path = os.path.join(
        root_dataset_dir,
        f"{dataset_name}_groundtruth.ivecs"
    )

    process_search_cpu_batched(
        dataset_name=dataset_name,
        base_path=base_path,
        query_path=query_path,
        groundtruth_path=groundtruth_path,
        topk=100,
        query_batch_size=100,
        metric="euclidean",
        n_jobs=-1,
    )