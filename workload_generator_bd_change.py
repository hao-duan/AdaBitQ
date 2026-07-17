# -*- coding: utf-8 -*-
"""
Dynamic base-vector workload generator with mixed inserts/deletes.
Each round uses csf_u_list to control update locality strength.
It also prints per-round statistics:
1) Number of clusters covered by this round's inserts/deletes, TopK coverage,
   entropy, and effective cluster count (Neff)
2) Number of nonempty clusters in the current active set, TopK coverage,
   entropy, and effective cluster count (Neff)
3) Whether this round's inserts/deletes are more concentrated in a few clusters,
   shown by topK, entropy, and Neff

Important constraints:
- Centroids stay fixed throughout and are not updated by inserts or deletes.
- Groundtruth is regenerated after each round changes the base set (process_search).
- A corresponding clusterids file is generated after each round changes the base set.
  Mixed inserts/deletes first filter old clusterids, then use incremental_insert2
  to append clusterids for inserted vectors.

- Centroids remain unchanged.
- Initialization is no longer fully random; it samples only from part of the clusters.
- Each round prioritizes activating new clusters from currently empty clusters.
- Each round prioritizes clearing some of the currently sparsest clusters.

- Query access statistics use an actual access simulation: with fixed centroid-distance
  ordering, skip empty clusters and accumulate candidates. Otherwise, the nearest-cluster
  distribution would not change.
"""

import os
import shutil
import random
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, Union, List, Dict

try:
    import cupy as cp
    from cuml.neighbors import NearestNeighbors as NearestNeighbors_GPU
    GPU_AVAILABLE = True
except Exception:
    from sklearn.neighbors import NearestNeighbors as NearestNeighbors_CPU
    GPU_AVAILABLE = False
    cp = None

from tqdm import tqdm

from utils_python.data_rw import read_fvecs, read_ivecs, save_fvecs
from utils_python.bruteforce_search import process_search
from python.ivf_increment import write_ivecs, incremental_insert2


def _to_np(x):
    if GPU_AVAILABLE and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return x

def assign_query_clusters_by_centroids(Q, C, n_neighbors=1, metric="euclidean", use_gpu_if_available=True):
    """
    Use the existing NearestNeighbors_GPU/CPU to run k-NN search on Q.
    Assign each query vector to the nearest n_neighbors centroids.

    Returns
    ----
    n_neighbors == 1:
        (Nq,) int32
    n_neighbors > 1:
        (Nq, n_neighbors) int32
    """
    Q = np.asarray(Q, dtype=np.float32)
    C = np.asarray(C, dtype=np.float32)

    if n_neighbors <= 0:
        raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")

    if use_gpu_if_available and GPU_AVAILABLE:
        nn = NearestNeighbors_GPU(
            n_neighbors=n_neighbors,
            algorithm="brute",
            metric=metric,
        )
        nn.fit(C)
        _, inds = nn.kneighbors(Q)
        inds = _to_np(inds)
    else:
        nn = NearestNeighbors_CPU(
            n_neighbors=n_neighbors,
            algorithm="brute",
            metric=metric,
            n_jobs=1,
        )
        nn.fit(C)
        _, inds = nn.kneighbors(Q)

    inds = inds.astype(np.int32)
    if n_neighbors == 1:
        return inds[:, 0]
    return inds

@dataclass
class WorkloadConfig:
    """
      - s0: Initial active ratio or absolute count.
      - update_ratio: Total per-round update count U = update_ratio * Nb.
      - del_frac_range: p_del ~ Uniform(a,b), n_del = round(p_del*U), n_ins = U - n_del
    Locality control:
      - csf_u_list: One csf_u per round. Recommended length >= num_rounds.
        Larger csf_u means more local updates, concentrated in fewer clusters.
    Centroids:
      - centroids stay fixed throughout and are not updated.
    """
    s0: Union[float, int] = 0.5
    update_ratio: float = 0.1
    del_frac_range: Tuple[float, float] = (0.3, 0.7)
    del_frac_list: Optional[List[float]] = None  # If provided, use this list for per-round p_del and override del_frac_range.
    csf_u_list: Optional[List[float]] = None  # Corresponds to V1..Vnum_rounds.
    seed: int = 42
    metric: str = "euclidean"
    use_gpu_if_available: bool = True

    # ========= Added: cluster occupancy evolution control =========
    init_cluster_frac: float = 0.5  # Initially sample only from alpha*K clusters, such as alpha=1/2 or 1/3.
    activate_clusters_per_round: int = 16    # Number of currently empty clusters to prioritize activating per round.
    deactivate_clusters_per_round: int = 8  # Number of currently sparsest nonempty clusters to prioritize clearing per round.
    sparse_cluster_threshold: int = 128      # Sparse-cluster threshold: active count in a cluster <= this value.
                                            # This can also be set lower, such as 16 or 32.

    # ========= Added: actual query access simulation parameters =========
    q_topL: int = 128                       # Precompute the nearest L clusters for each query. Larger L is more stable.
    target_candidates: int = 2000           # Candidate budget for simulated access; stop once cumulative cluster capacity reaches it.
    max_probe: int = 64                     # Max nonempty clusters to visit, preventing excessive probing in edge cases.

    # ========= Added: controls for intentionally creating jumps =========
    jump_mode: bool = True  # Whether to enable the alternating jump strategy.
    group_frac: float = 0.5  # Fraction assigned to group A; the rest goes to group B.
    hotness_use_weighted: bool = True  # Use rank-weighted hotness for grouping.

    # Deletion cap parameters that directly disrupt early stopping.
    cap_candidates_frac: float = 0.25  # Hot-cluster capacity cap: cap = cap_candidates_frac * target_candidates.
    min_cap: int = 64  # Minimum cap value to avoid compressing too aggressively.

    # Alternation logic.
    flip_every: int = 1  # Switch A/B every flip_every rounds.


def sample_clustered_indices(cluster_ids, num_samples, csf, rng, candidate_mask):
    """
    Sample without replacement from the candidate set specified by candidate_mask,
    using cluster-biased sampling.
    Larger csf means more locality: each selected cluster contributes a higher
    internal sampling ratio, so fewer clusters are needed to collect enough samples.
    """
    cluster_ids = np.asarray(cluster_ids, dtype=np.int32).ravel()
    N = cluster_ids.shape[0]

    if candidate_mask is None:
        candidate_mask = np.ones(N, dtype=bool)
    else:
        candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
        assert candidate_mask.shape[0] == N

    candidates = np.nonzero(candidate_mask)[0]
    Ncand = candidates.size

    if Ncand == 0 or num_samples <= 0:
        return np.empty((0,), dtype=np.int32)

    if Ncand <= num_samples:
        return candidates.astype(np.int32)

    cand_cluster_ids = cluster_ids[candidates]
    order = np.argsort(cand_cluster_ids, kind="mergesort")
    cand_cluster_sorted = cand_cluster_ids[order]
    cand_local_sorted = order

    unique_clusters, first_idx, counts = np.unique(
        cand_cluster_sorted, return_index=True, return_counts=True
    )

    # Shuffle cluster order to avoid always prioritizing fixed clusters.
    cluster_order = np.arange(unique_clusters.size)
    rng.shuffle(cluster_order)

    selected_local = np.zeros(Ncand, dtype=bool)
    selected_count = 0

    for idx_cluster in cluster_order:
        if selected_count >= num_samples:
            break

        start = first_idx[idx_cluster]
        cnt = counts[idx_cluster]
        if cnt <= 0:
            continue

        locs = cand_local_sorted[start:start + cnt]

        # Samples per cluster: ceil(csf*cnt), at least 1.
        k = int(np.ceil(csf * cnt))
        k = max(1, k)
        k = min(k, num_samples - selected_count, cnt)
        if k <= 0:
            continue

        chosen_local = rng.choice(locs, size=k, replace=False)
        selected_local[chosen_local] = True
        selected_count += k

    # If still short, fill uniformly from the remaining candidates.
    if selected_count < num_samples:
        remaining_local = np.flatnonzero(~selected_local)
        if remaining_local.size > 0:
            k = min(num_samples - selected_count, remaining_local.size)
            extra_local = rng.choice(remaining_local, size=k, replace=False)
            selected_local[extra_local] = True
            selected_count += k

    selected_global = candidates[selected_local]
    if selected_global.size > num_samples:
        keep = rng.choice(selected_global.size, size=num_samples, replace=False)
        selected_global = selected_global[keep]

    return selected_global.astype(np.int32)


def assign_to_nearest_centroids(X, C, metric="euclidean", use_gpu_if_available=True):
    """
    Assign the nearest centroid id to each vector in X.
    Return shape (N,) int32.
    """
    X = np.asarray(X, dtype=np.float32)
    C = np.asarray(C, dtype=np.float32)

    if use_gpu_if_available and GPU_AVAILABLE:
        nn = NearestNeighbors_GPU(n_neighbors=1, algorithm="brute", metric=metric)
        nn.fit(C)
        _, inds = nn.kneighbors(X)
        inds = _to_np(inds)
        return inds[:, 0].astype(np.int32)

    nn = NearestNeighbors_CPU(n_neighbors=1, algorithm="brute", metric=metric, n_jobs=1)
    nn.fit(C)
    _, inds = nn.kneighbors(X)
    return inds[:, 0].astype(np.int32)


def _init_active_ids(Nb: int, s0: Union[float, int], rng: np.random.Generator) -> np.ndarray:
    """Initialize active-set indices by sampling from the full database without replacement."""
    if isinstance(s0, int):
        init_size = int(s0)
    else:
        init_size = int(round(float(s0) * Nb))
    init_size = max(0, min(init_size, Nb))
    init_ids = rng.choice(Nb, size=init_size, replace=False).astype(np.int32)
    return init_ids

def _choose_seed_clusters(
    *,
    base_cluster_ids_full: np.ndarray,
    cluster_num: int,
    init_cluster_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Choose a batch of seed clusters for biased active-set initialization.

    Goals:
      - Sample initial active vectors only from seed_clusters to avoid fully global randomness.
      - The number of seed_clusters is about init_cluster_frac * cluster_num.

    Returns:
      seed_clusters: (K,) int32
    """
    if not (0.0 < float(init_cluster_frac) <= 1.0):
        raise ValueError(f"init_cluster_frac must be in (0, 1], got {init_cluster_frac}")

    # Choose only from clusters that appear in the full database to avoid fully empty clusters.
    present = np.unique(base_cluster_ids_full.astype(np.int32))
    present = present[(present >= 0) & (present < cluster_num)]
    if present.size == 0:
        raise ValueError("No valid cluster id found in base_cluster_ids_full")

    target_k = int(np.ceil(float(init_cluster_frac) * float(cluster_num)))
    target_k = max(1, min(target_k, present.size))

    seed_clusters = rng.choice(present, size=target_k, replace=False).astype(np.int32)
    return seed_clusters


def _init_active_ids_biased_by_clusters(
    *,
    Nb: int,
    s0: Union[float, int],
    rng: np.random.Generator,
    base_cluster_ids_full: np.ndarray,
    cluster_num: int,
    init_cluster_frac: float,
) -> np.ndarray:
    """
    Initialize active-set indices with cluster bias:
      - First choose a subset of seed_clusters with ratio init_cluster_frac.
      - Sample init_size active vectors only from full-database vectors in those clusters.

    Returns:
      init_ids: (init_size,) int32
    """
    base_cluster_ids_full = np.asarray(base_cluster_ids_full, dtype=np.int32).reshape(-1)
    if base_cluster_ids_full.shape[0] != Nb:
        raise ValueError(f"Nb={Nb} does not match base_cluster_ids_full rows {base_cluster_ids_full.shape[0]}")

    # Compute init_size.
    if isinstance(s0, int):
        init_size = int(s0)
    else:
        init_size = int(round(float(s0) * Nb))
    init_size = max(0, min(init_size, Nb))
    if init_size == 0:
        return np.empty((0,), dtype=np.int32)

    # Choose seed clusters.
    seed_clusters = _choose_seed_clusters(
        base_cluster_ids_full=base_cluster_ids_full,
        cluster_num=cluster_num,
        init_cluster_frac=init_cluster_frac,
        rng=rng,
    )

    # Candidate vectors: full-database indices that belong to seed_clusters.
    seed_mask = np.isin(base_cluster_ids_full, seed_clusters)
    candidates = np.nonzero(seed_mask)[0].astype(np.int32)

    if candidates.size == 0:
        # This should not happen because seed_clusters are chosen from present clusters.
        # Fallback: degrade to global random sampling.
        candidates = np.arange(Nb, dtype=np.int32)

    if candidates.size <= init_size:
        # If there are not enough candidates, take all of them.
        init_ids = candidates
    else:
        init_ids = rng.choice(candidates, size=init_size, replace=False).astype(np.int32)

    # Shuffle once so later active_ids_ordered is not affected by candidate distribution order.
    rng.shuffle(init_ids)
    return init_ids

def pick_deletions_to_suppress_hot_clusters(
    base_cluster_ids_full: np.ndarray,
    active_mask: np.ndarray,
    cluster_num: int,
    n_del: int,
    deactivate_clusters_per_round: int,
    rng: np.random.Generator,
    access_counts: np.ndarray,
) -> np.ndarray:
    """
    Change B: Prefer deleting from the hottest accessed clusters, trying to
    empty those clusters or at least thin them significantly.
    access_counts comes from simulate_query_access_by_nonempty_probing.
    """
    if n_del <= 0:
        return np.empty((0,), dtype=np.int32)

    active_clusters = base_cluster_ids_full[active_mask]
    if active_clusters.size == 0:
        return np.empty((0,), dtype=np.int32)

    occ = np.bincount(active_clusters.astype(np.int32), minlength=cluster_num).astype(np.int64)
    nonempty = np.flatnonzero(occ > 0)
    if nonempty.size == 0:
        return np.empty((0,), dtype=np.int32)

    # Sort nonempty clusters by access count and choose top k.
    hot_vals = access_counts[nonempty].astype(np.int64)
    order = np.argsort(hot_vals)[::-1]
    k = min(int(deactivate_clusters_per_round), nonempty.size)
    chosen_clusters = nonempty[order[:k]].astype(np.int32)

    delete_list = []
    remaining = n_del

    # Try to empty these hot clusters.
    for c in chosen_clusters:
        if remaining <= 0:
            break
        idx_in_c = np.nonzero(active_mask & (base_cluster_ids_full == c))[0]
        if idx_in_c.size == 0:
            continue
        take = min(idx_in_c.size, remaining)
        pick = rng.choice(idx_in_c, size=take, replace=False)
        delete_list.append(pick.astype(np.int32))
        remaining -= take

    if not delete_list:
        return np.empty((0,), dtype=np.int32)

    return np.concatenate(delete_list).astype(np.int32)

def pick_deletions_to_cap_hot_clusters(
    base_cluster_ids_full: np.ndarray,
    active_mask: np.ndarray,
    cluster_num: int,
    n_del: int,
    rng: np.random.Generator,
    access_counts: np.ndarray,
    target_group_mask: np.ndarray,
    cap: int,
) -> np.ndarray:
    """
    Pick the currently hottest nonempty clusters inside target_group and cap them at cap.
    The goal is to reduce hot-cluster capacity below cap and directly disrupt early stopping.
    """
    if n_del <= 0:
        return np.empty((0,), dtype=np.int32)

    active_clusters = base_cluster_ids_full[active_mask]
    if active_clusters.size == 0:
        return np.empty((0,), dtype=np.int32)

    occ = np.bincount(active_clusters.astype(np.int32), minlength=cluster_num).astype(np.int64)
    nonempty = np.flatnonzero(occ > 0)
    if nonempty.size == 0:
        return np.empty((0,), dtype=np.int32)

    # Limit candidates to the target group.
    cand_clusters = nonempty[target_group_mask[nonempty]]
    if cand_clusters.size == 0:
        return np.empty((0,), dtype=np.int32)

    # Prioritize the hottest accessed clusters.
    hot_vals = access_counts[cand_clusters].astype(np.int64)
    order = np.argsort(hot_vals)[::-1]
    cand_clusters = cand_clusters[order]

    delete_list = []
    remaining = int(n_del)

    for c in cand_clusters:
        if remaining <= 0:
            break

        cur = int(occ[c])
        if cur <= cap:
            continue

        need = cur - cap
        take = min(need, remaining)

        idx_in_c = np.nonzero(active_mask & (base_cluster_ids_full == c))[0]
        if idx_in_c.size == 0:
            continue

        # Randomly delete take vectors from this cluster to apply the cap.
        pick = rng.choice(idx_in_c, size=take, replace=False).astype(np.int32)
        delete_list.append(pick)
        remaining -= take

    if not delete_list:
        return np.empty((0,), dtype=np.int32)
    return np.concatenate(delete_list).astype(np.int32)

def pick_deletions_to_clear_hot_clusters_in_group(
    base_cluster_ids_full: np.ndarray,
    active_mask: np.ndarray,
    cluster_num: int,
    n_del: int,
    rng: np.random.Generator,
    access_counts: np.ndarray,
    target_group_mask: np.ndarray,
    clear_topM: int,
) -> np.ndarray:
    """
    Sort nonempty clusters in target_group by access hotness, choose topM,
    and try to empty them until n_del is exhausted.
    This is a strong strategy for creating jumps.
    """
    if n_del <= 0:
        return np.empty((0,), dtype=np.int32)

    active_clusters = base_cluster_ids_full[active_mask]
    if active_clusters.size == 0:
        return np.empty((0,), dtype=np.int32)

    occ = np.bincount(active_clusters.astype(np.int32), minlength=cluster_num).astype(np.int64)
    nonempty = np.flatnonzero(occ > 0)
    cand = nonempty[target_group_mask[nonempty]]
    if cand.size == 0:
        return np.empty((0,), dtype=np.int32)

    hot = access_counts[cand].astype(np.int64)
    order = np.argsort(hot)[::-1]
    cand = cand[order]

    M = min(int(clear_topM), cand.size)
    cand = cand[:M]

    delete_list = []
    remaining = int(n_del)

    for c in cand:
        if remaining <= 0:
            break
        idx = np.nonzero(active_mask & (base_cluster_ids_full == c))[0]
        if idx.size == 0:
            continue
        take = min(idx.size, remaining)
        pick = rng.choice(idx, size=take, replace=False).astype(np.int32)
        delete_list.append(pick)
        remaining -= take

    if not delete_list:
        return np.empty((0,), dtype=np.int32)
    return np.concatenate(delete_list).astype(np.int32)

def pick_insertions_to_activate_empty_clusters(
    base_cluster_ids_full: np.ndarray,
    active_mask: np.ndarray,
    cluster_num: int,
    n_ins: int,
    activate_clusters_per_round: int,
    rng: np.random.Generator,
    cluster_hotness: np.ndarray,
) -> np.ndarray:
    """
    Change A: Prefer activating empty clusters with the highest query hotness,
    instead of random empty clusters.
    """
    if n_ins <= 0:
        return np.empty((0,), dtype=np.int32)

    inactive_mask = ~active_mask
    if not np.any(inactive_mask):
        return np.empty((0,), dtype=np.int32)

    active_clusters = base_cluster_ids_full[active_mask]
    counts = np.bincount(active_clusters.astype(np.int32), minlength=cluster_num).astype(np.int64)
    empty_clusters = np.flatnonzero(counts == 0)

    if empty_clusters.size == 0:
        return np.empty((0,), dtype=np.int32)

    # Sort empty clusters by hotness and take top k.
    k = min(int(activate_clusters_per_round), empty_clusters.size)
    hot_vals = cluster_hotness[empty_clusters]
    order = np.argsort(hot_vals)[::-1]  # Hotness from high to low.
    chosen = empty_clusters[order[:k]].astype(np.int32)

    # Allocate n_ins to these clusters as much as possible.
    per = max(1, int(np.ceil(n_ins / float(k))))

    insert_list = []
    remaining = n_ins

    for c in chosen:
        if remaining <= 0:
            break
        cand = np.nonzero(inactive_mask & (base_cluster_ids_full == c))[0]
        if cand.size == 0:
            continue
        take = min(per, cand.size, remaining)
        pick = rng.choice(cand, size=take, replace=False)
        insert_list.append(pick.astype(np.int32))
        remaining -= take

    if not insert_list:
        return np.empty((0,), dtype=np.int32)

    # If still short, fill uniformly from remaining inactive vectors.
    if remaining > 0:
        already = np.concatenate(insert_list)
        mark = np.zeros(active_mask.shape[0], dtype=bool)
        mark[already] = True
        cand_rest = np.nonzero(inactive_mask & (~mark))[0]
        if cand_rest.size > 0:
            take = min(remaining, cand_rest.size)
            extra = rng.choice(cand_rest, size=take, replace=False).astype(np.int32)
            insert_list.append(extra)

    res = np.concatenate(insert_list).astype(np.int32)
    if res.size > n_ins:
        keep = rng.choice(res.size, size=n_ins, replace=False)
        res = res[keep]
    return res

def pick_insertions_to_activate_empty_clusters_in_group(
    base_cluster_ids_full: np.ndarray,
    active_mask: np.ndarray,
    cluster_num: int,
    n_ins: int,
    rng: np.random.Generator,
    dynamic_hotness: np.ndarray,
    target_group_mask: np.ndarray,
    activate_clusters_per_round: int,
) -> np.ndarray:
    """
    In the target group, prefer activating empty clusters with the highest dynamic hotness.
    dynamic_hotness is recommended to be access_counts_pre or a weighted variant.
    """
    if n_ins <= 0:
        return np.empty((0,), dtype=np.int32)

    inactive_mask = ~active_mask
    if not np.any(inactive_mask):
        return np.empty((0,), dtype=np.int32)

    active_clusters = base_cluster_ids_full[active_mask]
    occ = np.bincount(active_clusters.astype(np.int32), minlength=cluster_num).astype(np.int64)
    empty_clusters = np.flatnonzero(occ == 0)
    if empty_clusters.size == 0:
        return np.empty((0,), dtype=np.int32)

    # Limit candidates to empty clusters inside the target group.
    empty_in_group = empty_clusters[target_group_mask[empty_clusters]]
    if empty_in_group.size == 0:
        return np.empty((0,), dtype=np.int32)

    k = min(int(activate_clusters_per_round), empty_in_group.size)
    hot_vals = dynamic_hotness[empty_in_group].astype(np.float64)
    order = np.argsort(hot_vals)[::-1]
    chosen_clusters = empty_in_group[order[:k]].astype(np.int32)

    per = max(1, int(np.ceil(n_ins / float(k))))
    insert_list = []
    remaining = int(n_ins)

    for c in chosen_clusters:
        if remaining <= 0:
            break
        cand = np.nonzero(inactive_mask & (base_cluster_ids_full == c))[0]
        if cand.size == 0:
            continue
        take = min(per, cand.size, remaining)
        pick = rng.choice(cand, size=take, replace=False).astype(np.int32)
        insert_list.append(pick)
        remaining -= take

    if not insert_list:
        return np.empty((0,), dtype=np.int32)

    # If still short, fill from inactive vectors inside the group.
    if remaining > 0:
        group_inactive = np.nonzero(inactive_mask & target_group_mask[base_cluster_ids_full])[0]
        if group_inactive.size > 0:
            already = np.concatenate(insert_list)
            mark = np.zeros(active_mask.shape[0], dtype=bool)
            mark[already] = True
            group_inactive = group_inactive[~mark[group_inactive]]
            take = min(remaining, group_inactive.size)
            if take > 0:
                extra = rng.choice(group_inactive, size=take, replace=False).astype(np.int32)
                insert_list.append(extra)

    res = np.concatenate(insert_list).astype(np.int32)
    if res.size > n_ins:
        keep = rng.choice(res.size, size=n_ins, replace=False)
        res = res[keep]
    return res

def simulate_query_access_by_nonempty_probing(
    q_topL_clusters: np.ndarray,
    active_cluster_counts: np.ndarray,
    target_candidates: int,
    max_probe: int,
):
    """
    Simulate actual access under fixed centroid-distance ordering:
      - For each query, traverse q_topL_clusters[q] from nearest to farthest.
      - Skip empty clusters where count == 0.
      - Accumulate candidates with candidate_count += count.
      - Stop when target_candidates is reached or probe reaches max_probe.
    Outputs:
      - access_counts: (K,) number of visits per cluster.
      - avg_probe: average number of nonempty clusters visited.
      - probe_hist: simple histogram statistics, optional.
    """
    L = q_topL_clusters.shape[1]
    K = active_cluster_counts.shape[0]
    access_counts = np.zeros(K, dtype=np.int64)

    total_probe = 0
    Nq = q_topL_clusters.shape[0]
    max_probe = int(max_probe)
    target_candidates = int(target_candidates)

    for i in range(Nq):
        acc = 0
        probes = 0
        for j in range(L):
            c = int(q_topL_clusters[i, j])
            if active_cluster_counts[c] <= 0:
                continue
            access_counts[c] += 1
            probes += 1
            acc += int(active_cluster_counts[c])
            if probes >= max_probe:
                break
            if acc >= target_candidates:
                break
        total_probe += probes

    avg_probe = float(total_probe) / float(max(Nq, 1))
    return {
        "access_counts": access_counts,
        "avg_probe": avg_probe,
    }

def compute_cluster_hotness_for_grouping(q_topL_clusters: np.ndarray, n_clusters: int, weighted: bool) -> np.ndarray:
    """
    Use query topL clusters as cluster hotness for grouping.
    When weighted=True, earlier ranks receive larger weights.
    """
    flat = q_topL_clusters.reshape(-1).astype(np.int32)
    if not weighted:
        hot = np.bincount(flat, minlength=n_clusters).astype(np.float64)
        return hot

    Nq, L = q_topL_clusters.shape
    w = 1.0 / (np.arange(L, dtype=np.float64) + 1.0)
    wflat = np.tile(w, Nq)
    hot = np.bincount(flat, weights=wflat, minlength=n_clusters).astype(np.float64)
    return hot


def build_alternating_cluster_groups(q_topL_clusters: np.ndarray, n_clusters: int, group_frac: float, weighted: bool):
    """
    Split clusters into group A and group B after sorting by potential hotness,
    ensuring both groups strongly affect access.
    """
    if not (0.0 < group_frac < 1.0):
        raise ValueError(f"group_frac must be in (0, 1), got {group_frac}")

    hot = compute_cluster_hotness_for_grouping(q_topL_clusters, n_clusters, weighted=weighted)
    order = np.argsort(hot)[::-1]  # Hotness from high to low.
    cut = int(np.ceil(group_frac * n_clusters))
    cut = max(1, min(cut, n_clusters - 1))

    A = order[:cut].astype(np.int32)
    B = order[cut:].astype(np.int32)

    A_set = np.zeros(n_clusters, dtype=bool)
    B_set = np.zeros(n_clusters, dtype=bool)
    A_set[A] = True
    B_set[B] = True
    return A_set, B_set

def _sample_mixed_update_counts(
    Nb: int,
    cfg: WorkloadConfig,
    rng: np.random.Generator,
    active_size: int,
    inactive_size: int,
    round_idx_1based: int,
):
    """
    The total per-round update budget is fixed at U=update_ratio*Nb.
    - If cfg.del_frac_list is set: p_del = del_frac_list[r-1], using the last
      value when the round index is out of range.
    - Otherwise: p_del ~ Uniform(a,b) from del_frac_range.

    Returns: U, n_ins, n_del, p_del, clipped by available active/inactive counts.
    """
    U = int(round(cfg.update_ratio * Nb))
    U = max(0, U)

    if U == 0:
        return 0, 0, 0, 0.0

    # 1) Get p_del.
    if cfg.del_frac_list is not None and len(cfg.del_frac_list) > 0:
        i = min(round_idx_1based - 1, len(cfg.del_frac_list) - 1)
        p_del = float(cfg.del_frac_list[i])
    else:
        a, b = cfg.del_frac_range
        if not (0.0 <= a <= b <= 1.0):
            raise ValueError(f"del_frac_range must be in [0, 1], got {cfg.del_frac_range}")
        p_del = float(rng.uniform(a, b))

    if not (0.0 <= p_del <= 1.0):
        raise ValueError(f"p_del must be in [0, 1], got {p_del}")

    # 2) Compute delete/insert counts.
    n_del = int(round(p_del * U))
    n_ins = U - n_del

    # 3) Clip to available limits.
    n_del = min(n_del, active_size)
    n_ins = min(n_ins, inactive_size)

    return U, n_ins, n_del, p_del

def _filter_clusterids_by_keep_mask(old_clusterids_path: str, keep_mask: np.ndarray, out_path: str):
    """
    Filter rows from old clusterids (ivecs) using keep_mask.
    The number of rows in old_clusterids_path must equal the number of vectors
    in the previous round's base set, i.e. len(active_ids_ordered).
    """
    old_ids = read_ivecs(old_clusterids_path)
    old_ids = np.asarray(old_ids, dtype=np.int32)

    if old_ids.ndim == 1:
        old_ids = old_ids.reshape(-1, 1)

    assert old_ids.shape[0] == keep_mask.shape[0], \
        f"clusterids row count mismatch: {old_ids.shape[0]} vs keep_mask {keep_mask.shape[0]}"

    new_ids = old_ids[keep_mask]
    write_ivecs(out_path, new_ids.astype(np.int32))


def _csf_for_round(cfg: WorkloadConfig, round_idx_1based: int) -> float:
    """
    Get the csf_u for round round_idx_1based (V1..Vnum_rounds).
    If the list is too short, use its last value.
    """
    if cfg.csf_u_list is None or len(cfg.csf_u_list) == 0:
        return 1.0
    i = min(round_idx_1based - 1, len(cfg.csf_u_list) - 1)
    csf = float(cfg.csf_u_list[i])
    if csf <= 0:
        raise ValueError(f"csf_u must be > 0, got {csf}")
    return csf


def _dist_stats_from_cluster_ids(cluster_ids_1d: np.ndarray, n_clusters: int, topk: int = 10) -> Dict[str, float]:
    """
    Given cluster ids, such as the clusters for inserted vectors, compute distribution statistics:
      - Number of covered clusters.
      - topK coverage.
      - Entropy using natural logarithm.
      - Neff = 1/sum(p^2), the effective number of clusters.
    """
    if cluster_ids_1d.size == 0:
        return {
            "n_clusters_hit": 0.0,
            "topk_cov": 0.0,
            "entropy": 0.0,
            "neff": 0.0,
        }

    counts = np.bincount(cluster_ids_1d.astype(np.int32), minlength=n_clusters).astype(np.int64)
    total = float(counts.sum())
    if total <= 0:
        return {
            "n_clusters_hit": 0.0,
            "topk_cov": 0.0,
            "entropy": 0.0,
            "neff": 0.0,
        }

    p = counts.astype(np.float64) / total
    eps = 1e-12

    n_hit = float(np.sum(counts > 0))
    topk_cov = float(np.sum(np.sort(p)[::-1][:max(1, topk)]))
    entropy = float(-np.sum(np.where(p > 0, p * np.log(p + eps), 0.0)))
    neff = float(1.0 / (np.sum(p * p) + eps))

    return {
        "n_clusters_hit": n_hit,
        "topk_cov": topk_cov,
        "entropy": entropy,
        "neff": neff,
    }


def _active_stats_from_active_mask(active_mask: np.ndarray, base_cluster_ids_full: np.ndarray, n_clusters: int, topk: int = 10):
    """
    Compute distribution statistics for the current active set over clusters.
    """
    active_clusters = base_cluster_ids_full[active_mask]
    return _dist_stats_from_cluster_ids(active_clusters, n_clusters=n_clusters, topk=topk)

def summarize_query_cluster_access(
    q_cluster_ids,
    sampled_q_idx,
    candidate_mask=None,
    n_clusters=None,
    normalize=True,
    compute_js=True,
):
    """
    Summarize how query-to-cluster access changes before vs. after sampling:
      - Before sampling: number of queries contained in each cluster, considering
        only queries allowed by candidate_mask.
      - After sampling: access frequency per cluster based on sampled_q_idx.
    """
    q_cluster_ids = np.asarray(q_cluster_ids, dtype=np.int32).ravel()
    sampled_q_idx = np.asarray(sampled_q_idx, dtype=np.int64).ravel()

    Nq = q_cluster_ids.shape[0]

    if n_clusters is None:
        n_clusters = int(q_cluster_ids.max()) + 1 if Nq > 0 else 0

    # 1) Define the "before sampling" query set using only the candidate set.
    if candidate_mask is None:
        candidate_mask = np.ones(Nq, dtype=bool)
    else:
        candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
        assert candidate_mask.shape[0] == Nq, "candidate_mask length must match q_cluster_ids"

    base_candidates = np.nonzero(candidate_mask)[0]
    base_clusters = q_cluster_ids[base_candidates] if base_candidates.size > 0 else np.empty((0,), dtype=np.int32)

    # Before sampling: number of queries contained in each cluster.
    orig_counts = np.bincount(base_clusters, minlength=n_clusters).astype(np.int64)

    # 2) After sampling: count how many times each cluster is accessed.
    sampled_clusters = q_cluster_ids[sampled_q_idx] if sampled_q_idx.size > 0 else np.empty((0,), dtype=np.int32)
    sampled_counts = np.bincount(sampled_clusters, minlength=n_clusters).astype(np.int64)

    result = {
        "orig_counts": orig_counts,
        "sampled_counts": sampled_counts,
    }

    if normalize:
        orig_total = orig_counts.sum()
        sampled_total = sampled_counts.sum()

        if orig_total > 0:
            orig_freq = orig_counts.astype(np.float64) / float(orig_total)
        else:
            orig_freq = np.ones_like(orig_counts, dtype=np.float64) / max(len(orig_counts), 1)

        if sampled_total > 0:
            sampled_freq = sampled_counts.astype(np.float64) / float(sampled_total)
        else:
            sampled_freq = np.ones_like(sampled_counts, dtype=np.float64) / max(len(sampled_counts), 1)

        result["orig_freq"] = orig_freq
        result["sampled_freq"] = sampled_freq

        if compute_js:
            eps = 1e-12
            p = orig_freq
            q = sampled_freq
            m = 0.5 * (p + q)

            def _safe_kl(a, b):
                a = np.clip(a, eps, None)
                b = np.clip(b, eps, None)
                return np.sum(a * (np.log(a) - np.log(b)))

            js = 0.5 * _safe_kl(p, m) + 0.5 * _safe_kl(q, m)
            result["js_divergence"] = float(js)

    return result

def compute_cluster_hotness_from_qtopL(q_topL_clusters: np.ndarray, n_clusters: int) -> np.ndarray:
    """
    Count how often each cluster appears in all queries' topL lists as hotness.
    Larger values mean the cluster is more likely to be accessed.
    """
    flat = q_topL_clusters.reshape(-1).astype(np.int32)
    hot = np.bincount(flat, minlength=n_clusters).astype(np.int64)
    return hot

def run_mixed_bd_change(
    *,
    dataset_name: str,
    root_dataset_dir: str,
    cluster_num: int,
    num_rounds: int,
    cfg: WorkloadConfig,
    base_path: str,
    query_path: str,
    centroids_path: str,
    clusterids_path_full: str,
    stats_topk: int = 10,
):
    """
    Generate data versions:
      - V0: initial base, groundtruth, and clusterids.
      - V1..Vnum_rounds: new base, groundtruth, and clusterids after each mixed update.

    Current version:
      1) Keeps centroids fixed and does not recluster.
      2) Samples the initial active set from only part of the clusters with bias.
      3) Prioritizes clearing sparse clusters during each deletion step.
      4) Prioritizes activating empty clusters during each insertion step.
      5) Defines query access as skipping empty clusters under fixed centroid
         top-L ordering and accumulating candidates until target_candidates or
         max_probe is reached.
    """

    rng = np.random.default_rng(cfg.seed)

    # Read the full-database base and query sets.
    X_db = read_fvecs(base_path, None)
    Q = read_fvecs(query_path, None)

    # Use fixed centroids without updates.
    C_fixed = read_fvecs(centroids_path, None)
    C_fixed = np.asarray(C_fixed, dtype=np.float32)
    assert C_fixed.ndim == 2 and C_fixed.shape[0] == cluster_num, \
        f"centroids shape mismatch: got {C_fixed.shape}, expected ({cluster_num}, dim)"

    # Static full-database cluster id for each vector, used to control sampling locality and cluster occupancy evolution.
    base_cluster_ids_full = read_ivecs(clusterids_path_full)
    base_cluster_ids_full = np.asarray(base_cluster_ids_full, dtype=np.int32).reshape(-1)

    Nb = X_db.shape[0]
    assert base_cluster_ids_full.shape[0] == Nb, "clusterids_full row count does not match X_db"

    os.makedirs(root_dataset_dir, exist_ok=True)

    # Copy fixed centroids to the output directory once; later versions copy this file only.
    fixed_centroids_path = os.path.join(root_dataset_dir, f"{dataset_name}_centroids_{cluster_num}_fixed.fvecs")
    shutil.copyfile(centroids_path, fixed_centroids_path)

    # Nearest cluster for each query, as a static reference. It may be unused for access stats but is useful for debugging.
    q_cluster_ids = assign_query_clusters_by_centroids(
        Q=Q,
        C=C_fixed,
        n_neighbors=1,
        metric=cfg.metric,
        use_gpu_if_available=cfg.use_gpu_if_available,
    )

    # Query top-L nearest-cluster order for actual access simulation.
    q_topL_clusters = assign_query_clusters_by_centroids(
        Q=Q,
        C=C_fixed,
        n_neighbors=int(cfg.q_topL),
        metric=cfg.metric,
        use_gpu_if_available=cfg.use_gpu_if_available,
    )

    A_group_mask, B_group_mask = build_alternating_cluster_groups(
        q_topL_clusters=q_topL_clusters,
        n_clusters=cluster_num,
        group_frac=cfg.group_frac,
        weighted=cfg.hotness_use_weighted,
    )

    # Initialize active set with biased cluster sampling instead of full-database random sampling.
    active_mask = np.zeros(Nb, dtype=bool)
    init_ids = _init_active_ids_biased_by_clusters(
        Nb=Nb,
        s0=cfg.s0,
        rng=rng,
        base_cluster_ids_full=base_cluster_ids_full,
        cluster_num=cluster_num,
        init_cluster_frac=cfg.init_cluster_frac,
    )
    active_mask[init_ids] = True

    # Base ordering strategy:
    # - Initial order is random because init_ids comes from random sampling.
    # - Keep the original order during deletion.
    # - Append new vectors at the end during insertion, sorting insert_ids for reproducibility.
    active_ids_ordered = init_ids.copy()

    # ---------------- V0 output ----------------
    base_v0_path = os.path.join(root_dataset_dir, f"{dataset_name}_base_bd_change.fvecs")
    base_v0 = X_db[active_ids_ordered]
    print(f'Initial dataset size: {len(base_v0)}')
    save_fvecs(base_v0, base_v0_path)

    gt_v0_path = os.path.join(root_dataset_dir, f"{dataset_name}_groundtruth_bd_change.ivecs")
    process_search((dataset_name, base_v0_path, query_path, gt_v0_path))

    # V0 clusterids: assign nearest clusters to base_v0 directly using fixed centroids.
    v0_cluster_assign = assign_to_nearest_centroids(
        base_v0, C_fixed, metric=cfg.metric, use_gpu_if_available=cfg.use_gpu_if_available
    ).astype(np.int32).reshape(-1, 1)

    clusterids_v0_path = os.path.join(root_dataset_dir, f"{dataset_name}_clusterids_{cluster_num}_bd_change.ivecs")
    write_ivecs(clusterids_v0_path, v0_cluster_assign)

    centroids_v0_path = os.path.join(root_dataset_dir, f"{dataset_name}_centroids_{cluster_num}_bd_change.fvecs")
    shutil.copyfile(fixed_centroids_path, centroids_v0_path)

    prev_clusterids_path = clusterids_v0_path

    # V0 statistics.
    active_stats_v0 = _active_stats_from_active_mask(
        active_mask, base_cluster_ids_full, n_clusters=cluster_num, topk=stats_topk
    )

    # V0: baseline actual access pattern based on current occupancy.
    active_cluster_counts_v0 = np.bincount(
        base_cluster_ids_full[active_mask].astype(np.int32),
        minlength=cluster_num
    ).astype(np.int64)

    access_sim_v0 = simulate_query_access_by_nonempty_probing(
        q_topL_clusters=q_topL_clusters,
        active_cluster_counts=active_cluster_counts_v0,
        target_candidates=cfg.target_candidates,
        max_probe=cfg.max_probe,
    )

    access_counts_v0 = access_sim_v0["access_counts"]
    avg_probe_v0 = access_sim_v0["avg_probe"]

    q_hit_v0 = int(np.sum(access_counts_v0 > 0))

    if access_counts_v0.sum() > 0:
        access_freq_v0 = access_counts_v0.astype(np.float64) / float(access_counts_v0.sum())
        k0 = min(max(1, stats_topk), access_freq_v0.shape[0])
        q_topk_v0 = float(np.sum(np.sort(access_freq_v0)[::-1][:k0]))
    else:
        access_freq_v0 = np.ones(cluster_num, dtype=np.float64) / float(cluster_num)
        q_topk_v0 = 0.0

    # Used to compute js_vs_prev, the JS divergence between adjacent rounds.
    access_freq_prev = access_freq_v0.copy()

    print(
        f"[V0] active={active_ids_ordered.size} "
        f"| QUERY_ACCESS(hit={q_hit_v0}, avg_probe={avg_probe_v0:.2f}, top{stats_topk}={q_topk_v0:.3f}, js_vs_init=0.0000) "
        f"| ACTIVE(hit={int(active_stats_v0['n_clusters_hit'])}, "
        f"top{stats_topk}={active_stats_v0['topk_cov']:.3f}, "
        f"H={active_stats_v0['entropy']:.3f}, neff={active_stats_v0['neff']:.1f})"
    )

    # ---------------- V1..Vnum_rounds ----------------
    for r in tqdm(range(1, num_rounds + 1), total=num_rounds):
        csf_u = _csf_for_round(cfg, r)

        active_size = int(active_mask.sum())
        inactive_size = int((~active_mask).sum())

        U, n_ins, n_del, p_del = _sample_mixed_update_counts(
            Nb, cfg, rng, active_size, inactive_size, round_idx_1based=r
        )

        active_cluster_counts_pre = np.bincount(
            base_cluster_ids_full[active_mask].astype(np.int32),
            minlength=cluster_num
        ).astype(np.int64)

        access_sim_pre = simulate_query_access_by_nonempty_probing(
            q_topL_clusters=q_topL_clusters,
            active_cluster_counts=active_cluster_counts_pre,
            target_candidates=cfg.target_candidates,
            max_probe=cfg.max_probe,
        )
        access_counts_pre = access_sim_pre["access_counts"]

        # Dynamic hotness can directly use access counts.
        dynamic_hotness = access_counts_pre.copy()

        # Mode switch for this round.
        flip = ((r - 1) // int(cfg.flip_every)) % 2  # Alternates between 0 and 1.
        if flip == 0:
            # Mode A: suppress A and activate B.
            del_group = A_group_mask
            ins_group = B_group_mask
        else:
            # Mode B: suppress B and activate A.
            del_group = B_group_mask
            ins_group = A_group_mask

        cap = int(max(cfg.min_cap, cfg.cap_candidates_frac * cfg.target_candidates))

        # 1) Delete: prioritize clearing sparse clusters.
        # delete_ids_primary = pick_deletions_to_cap_hot_clusters(
        #     base_cluster_ids_full=base_cluster_ids_full,
        #     active_mask=active_mask,
        #     cluster_num=cluster_num,
        #     n_del=n_del,
        #     rng=rng,
        #     access_counts=access_counts_pre,
        #     target_group_mask=del_group,
        #     cap=cap
        # )
        delete_ids_primary = pick_deletions_to_clear_hot_clusters_in_group(
            base_cluster_ids_full=base_cluster_ids_full,
            active_mask=active_mask,
            cluster_num=cluster_num,
            n_del=n_del,
            rng=rng,
            access_counts=access_counts_pre,
            target_group_mask=del_group,
            clear_topM=cfg.deactivate_clusters_per_round,  # Reuse this parameter.
        )
        if delete_ids_primary.size > 0:
            active_mask[delete_ids_primary] = False

        remaining_del = int(n_del - delete_ids_primary.size)

        delete_ids_secondary = np.empty((0,), dtype=np.int32)
        if remaining_del > 0:
            group_mask_on_points = del_group[base_cluster_ids_full]  # Whether each point belongs to del_group.
            delete_ids_secondary = sample_clustered_indices(
                cluster_ids=base_cluster_ids_full,
                num_samples=remaining_del,
                csf=csf_u,
                rng=rng,
                candidate_mask=(active_mask & group_mask_on_points),
            )
            if delete_ids_secondary.size > 0:
                active_mask[delete_ids_secondary] = False

        if delete_ids_primary.size + delete_ids_secondary.size > 0:
            delete_ids = np.concatenate([delete_ids_primary, delete_ids_secondary]).astype(np.int32)
        else:
            delete_ids = np.empty((0,), dtype=np.int32)

        # 2) Insert: prioritize activating empty clusters.
        insert_ids_primary = pick_insertions_to_activate_empty_clusters_in_group(
            base_cluster_ids_full=base_cluster_ids_full,
            active_mask=active_mask,
            cluster_num=cluster_num,
            n_ins=n_ins,
            rng=rng,
            dynamic_hotness=dynamic_hotness,
            target_group_mask=ins_group,
            activate_clusters_per_round=cfg.activate_clusters_per_round,
        )
        if insert_ids_primary.size > 0:
            active_mask[insert_ids_primary] = True

        remaining_ins = int(n_ins - insert_ids_primary.size)

        insert_ids_secondary = np.empty((0,), dtype=np.int32)
        if remaining_ins > 0:
            inactive_mask = ~active_mask
            group_mask_on_points = ins_group[base_cluster_ids_full]
            insert_ids_secondary = sample_clustered_indices(
                cluster_ids=base_cluster_ids_full,
                num_samples=remaining_ins,
                csf=csf_u,
                rng=rng,
                candidate_mask=(inactive_mask & group_mask_on_points),
            )
            if insert_ids_secondary.size > 0:
                active_mask[insert_ids_secondary] = True

        if insert_ids_primary.size + insert_ids_secondary.size > 0:
            insert_ids = np.concatenate([insert_ids_primary, insert_ids_secondary]).astype(np.int32)
        else:
            insert_ids = np.empty((0,), dtype=np.int32)

        # 3) Update base ordering: preserve order on deletion and append insertions.
        if delete_ids.size > 0:
            del_set = set(delete_ids.tolist())
            keep_mask_prev_order = np.array([i not in del_set for i in active_ids_ordered], dtype=bool)
        else:
            keep_mask_prev_order = np.ones(active_ids_ordered.shape[0], dtype=bool)

        insert_ids = np.asarray(insert_ids, dtype=np.int32)
        insert_ids.sort()

        new_active_ids_ordered = np.concatenate(
            [active_ids_ordered[keep_mask_prev_order], insert_ids]
        ).astype(np.int32)

        # 4) Save base V{r}.
        base_v_path = os.path.join(root_dataset_dir, f"{dataset_name}_base_bd_change_V{r}.fvecs")
        base_v = X_db[new_active_ids_ordered]
        print(f'Current dataset size: {len(base_v)}')
        save_fvecs(base_v, base_v_path)
        del base_v

        # 5) Generate GT V{r}.
        gt_v_path = os.path.join(root_dataset_dir, f"{dataset_name}_groundtruth_bd_change_V{r}.ivecs")
        process_search((dataset_name, base_v_path, query_path, gt_v_path))

        # 6) Update clusterids V{r}.
        # 6.1) Filter old clusterids and delete corresponding rows.
        filtered_old_clusterids_path = os.path.join(root_dataset_dir, f"tmp_filtered_clusterids_V{r}.ivecs")
        _filter_clusterids_by_keep_mask(
            old_clusterids_path=prev_clusterids_path,
            keep_mask=keep_mask_prev_order,
            out_path=filtered_old_clusterids_path,
        )

        # 6.2) Use incremental_insert2 to append this round's inserted cluster assignments after filtered old clusterids.
        clusterids_v_path = os.path.join(
            root_dataset_dir, f"{dataset_name}_clusterids_{cluster_num}_bd_change_V{r}.ivecs"
        )
        X_new = X_db[insert_ids] if insert_ids.size > 0 else np.empty((0, X_db.shape[1]), dtype=np.float32)

        incremental_insert2(
            old_cluster_path=filtered_old_clusterids_path,
            centroids_path=fixed_centroids_path,   # Fixed and not updated.
            new_data=X_new,
            output_path=clusterids_v_path,
            distance_metric="l2",
        )

        # 6.3) Copy the fixed centroids file each round. Content is unchanged; this only keeps files complete.
        centroids_v_path = os.path.join(
            root_dataset_dir, f"{dataset_name}_centroids_{cluster_num}_bd_change_V{r}.fvecs"
        )
        shutil.copyfile(fixed_centroids_path, centroids_v_path)

        # 7) Consistency check: clusterids row count must equal base row count.
        new_clusterids = read_ivecs(clusterids_v_path)
        new_clusterids = np.asarray(new_clusterids, dtype=np.int32)
        if new_clusterids.ndim == 1:
            new_clusterids = new_clusterids.reshape(-1, 1)

        assert new_clusterids.shape[0] == new_active_ids_ordered.shape[0], \
            f"[V{r}] clusterids rows {new_clusterids.shape[0]} != base rows {new_active_ids_ordered.shape[0]}"

        # 8) Print statistics: insert/delete cluster distributions, active cluster distribution, and actual access shift from V0.
        ins_clusters = base_cluster_ids_full[insert_ids] if insert_ids.size > 0 else np.empty((0,), dtype=np.int32)
        del_clusters = base_cluster_ids_full[delete_ids] if delete_ids.size > 0 else np.empty((0,), dtype=np.int32)

        ins_stats = _dist_stats_from_cluster_ids(ins_clusters, n_clusters=cluster_num, topk=stats_topk)
        del_stats = _dist_stats_from_cluster_ids(del_clusters, n_clusters=cluster_num, topk=stats_topk)
        act_stats = _active_stats_from_active_mask(active_mask, base_cluster_ids_full, n_clusters=cluster_num, topk=stats_topk)

        # Current round: actual access statistics based on occupancy.
        active_cluster_counts = np.bincount(
            base_cluster_ids_full[active_mask].astype(np.int32),
            minlength=cluster_num
        ).astype(np.int64)

        access_sim = simulate_query_access_by_nonempty_probing(
            q_topL_clusters=q_topL_clusters,
            active_cluster_counts=active_cluster_counts,
            target_candidates=cfg.target_candidates,
            max_probe=cfg.max_probe,
        )

        access_counts = access_sim["access_counts"]
        avg_probe = access_sim["avg_probe"]

        q_hit_cur = int(np.sum(access_counts > 0))

        if access_counts.sum() > 0:
            q_freq_cur = access_counts.astype(np.float64) / float(access_counts.sum())
            k = min(max(1, stats_topk), q_freq_cur.shape[0])
            q_topk_cur = float(np.sum(np.sort(q_freq_cur)[::-1][:k]))
        else:
            q_freq_cur = np.ones(cluster_num, dtype=np.float64) / float(cluster_num)
            q_topk_cur = 0.0

        # JS divergence between the current round's access distribution and V0.
        eps = 1e-12
        p = np.clip(access_freq_v0, eps, None)
        q = np.clip(q_freq_cur, eps, None)
        m = 0.5 * (p + q)
        js_vs_init = 0.5 * np.sum(p * (np.log(p) - np.log(m))) + 0.5 * np.sum(q * (np.log(q) - np.log(m)))
        js_vs_init = float(js_vs_init)

        p2 = np.clip(access_freq_prev, eps, None)
        q2 = np.clip(q_freq_cur, eps, None)
        m2 = 0.5 * (p2 + q2)
        js_vs_prev = 0.5 * np.sum(p2 * (np.log(p2) - np.log(m2))) + 0.5 * np.sum(q2 * (np.log(q2) - np.log(m2)))
        access_freq_prev = q_freq_cur.copy()

        print(
            f"[V{r}] csf_u={csf_u:g} U={U} p_del={p_del:.3f} del={delete_ids.size} ins={insert_ids.size} "
            f"| DEL(hit={int(del_stats['n_clusters_hit'])}, top{stats_topk}={del_stats['topk_cov']:.3f}, "
            f"H={del_stats['entropy']:.3f}, neff={del_stats['neff']:.1f}) "
            f"| INS(hit={int(ins_stats['n_clusters_hit'])}, top{stats_topk}={ins_stats['topk_cov']:.3f}, "
            f"H={ins_stats['entropy']:.3f}, neff={ins_stats['neff']:.1f}) "
            f"| QUERY_ACCESS(hit={q_hit_cur}, avg_probe={avg_probe:.2f}, top{stats_topk}={q_topk_cur:.3f}, js_vs_init={js_vs_init:.4f}, js_vs_prev={js_vs_prev:.4f}) "
            f"| ACTIVE(sz={new_active_ids_ordered.size}, hit={int(act_stats['n_clusters_hit'])}, "
            f"top{stats_topk}={act_stats['topk_cov']:.3f}, H={act_stats['entropy']:.3f}, neff={act_stats['neff']:.1f})"
        )

        # 9) Advance to the next round.
        active_ids_ordered = new_active_ids_ordered
        prev_clusterids_path = clusterids_v_path

    print("Done")

if __name__ == "__main__":
    random.seed(42)

    dataset_name = "msong"
    cluster_num = 4096

    root_dataset_dir = f"./data/{dataset_name}"

    base_path = os.path.join(root_dataset_dir, f"{dataset_name}_base.fvecs")
    query_path = os.path.join(root_dataset_dir, f"{dataset_name}_query.fvecs")
    centroids_path = os.path.join(root_dataset_dir, f"{dataset_name}_centroids_{cluster_num}.fvecs")
    clusterids_path_full = os.path.join(root_dataset_dir, f"{dataset_name}_clusterids_{cluster_num}.ivecs")

    csf_u_list = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    num_rounds = len(csf_u_list)

    cfg = WorkloadConfig(
        s0=0.5,  # Initial active set is 50% of Nb.
        update_ratio=0.20,  # U = 20%Nb.
        del_frac_range=(0.2, 0.3),  # Delete 20%-30% of U per round when del_frac_list is not provided.
        del_frac_list=[0.1, 0.1, 0.9, 0.1, 0.9, 0],  # for msong dataset # Overall growth, with large odd/even round differences.
                                                     # del_frac_list=[0.1, 0.1, 0.8, 0.1, 0.9, 0], for GIST dataset
        csf_u_list=csf_u_list,
        seed=42,

        init_cluster_frac=0.5,
        activate_clusters_per_round=32,
        deactivate_clusters_per_round=32,
        sparse_cluster_threshold=32,

        q_topL=128,
        target_candidates=500,
        max_probe=64,

        # Jump-related parameters.
        group_frac=0.5,
        hotness_use_weighted=True,
        cap_candidates_frac=0.12,
        min_cap=32,
        flip_every=1,
    )

    run_mixed_bd_change(
        dataset_name=dataset_name,
        root_dataset_dir=root_dataset_dir,
        cluster_num=cluster_num,
        num_rounds=num_rounds,
        cfg=cfg,
        base_path=base_path,
        query_path=query_path,
        centroids_path=centroids_path,
        clusterids_path_full=clusterids_path_full,
        stats_topk=10,
    )
