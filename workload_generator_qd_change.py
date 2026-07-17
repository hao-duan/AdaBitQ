import os
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any, Union

try:
    import cupy as cp
    from cuml.neighbors import NearestNeighbors as NearestNeighbors_GPU

    GPU_AVAILABLE = True
except Exception:
    from sklearn.neighbors import NearestNeighbors as NearestNeighbors_CPU

    GPU_AVAILABLE = False
    cp = None
import random
from tqdm import tqdm

from utils_python.data_rw import read_bvecs, read_fvecs, read_ivecs, save_fvecs
from utils_python.bruteforce_search import process_search


def _to_cp(x):
    if GPU_AVAILABLE:
        return cp.asarray(x)
    return x


def _to_np(x):
    if GPU_AVAILABLE and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return x


@dataclass
class WorkloadConfig:
    s0: Union[float, int]
    su: int
    rid: float  # use np.inf for insert-only
    csf_u: float
    rq: float
    update_base: bool = False
    csf_q: Optional[float] = None
    seed: Optional[int] = None


def compute_update_counts(su: int, rid: float) -> Tuple[int, int]:
    if su <= 0:
        return 0, 0

    if np.isinf(rid):
        n_delete = 0
        n_insert = su
    else:
        n_delete = int(round(su / (1.0 + rid)))
        n_insert = su - n_delete

    return max(n_insert, 0), max(n_delete, 0)


def sample_clustered_indices(cluster_ids, num_samples, csf, rng, candidate_mask):
    cluster_ids = np.asarray(cluster_ids, dtype=np.int32).ravel()
    N = cluster_ids.shape[0]

    if candidate_mask is None:
        candidate_mask = np.ones(N, dtype=bool)
    else:
        candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
        assert candidate_mask.shape[0] == N, "candidate_mask length must match cluster_ids"

    candidates = np.nonzero(candidate_mask)[0]
    Ncand = candidates.size

    if Ncand == 0 or num_samples <= 0:
        return np.empty((0,), dtype=np.int32)

    if Ncand <= num_samples:
        return candidates.copy().astype(np.int32)

    cand_cluster_ids = cluster_ids[candidates]  # (Ncand,)

    order = np.argsort(cand_cluster_ids, kind="mergesort")
    cand_cluster_sorted = cand_cluster_ids[order]  # (Ncand,)
    cand_local_sorted = order  # (Ncand,)

    unique_clusters, first_idx, counts = np.unique(
        cand_cluster_sorted,
        return_index=True,
        return_counts=True,
    )
    n_clusters = unique_clusters.size

    cluster_order = np.arange(n_clusters)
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

        locs = cand_local_sorted[start:start + cnt]  # 1D int array, len=cnt

        k = int(np.ceil(csf * cnt))
        k = max(1, k)
        k = min(k, num_samples - selected_count, cnt)
        if k <= 0:
            continue

        chosen_local = rng.choice(locs, size=k, replace=False)
        selected_local[chosen_local] = True
        selected_count += k

    if selected_count < num_samples:
        remaining_local = np.flatnonzero(~selected_local)
        if remaining_local.size > 0:
            k = min(num_samples - selected_count, remaining_local.size)
            extra_local = rng.choice(remaining_local, size=k, replace=False)
            selected_local[extra_local] = True
            selected_count += k

    selected_global = candidates[selected_local]
    if selected_global.size > num_samples:
        keep_idx = rng.choice(selected_global.size, size=num_samples, replace=False)
        selected_global = selected_global[keep_idx]

    return selected_global.astype(np.int32)


def sample_clustered_indices_for_query(
        cluster_ids,
        num_samples,
        csf,
        rng,
        candidate_mask,
):
    cluster_ids = np.asarray(cluster_ids, dtype=np.int32).ravel()
    N = cluster_ids.shape[0]

    if candidate_mask is None:
        candidate_mask = np.ones(N, dtype=bool)
    else:
        candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
        assert candidate_mask.shape[0] == N, "candidate_mask length must match cluster_ids"

    candidates = np.nonzero(candidate_mask)[0]
    Ncand = candidates.size

    if Ncand == 0 or num_samples <= 0:
        return np.empty((0,), dtype=np.int32)

    cand_cluster_ids = cluster_ids[candidates]  # (Ncand,)

    order = np.argsort(cand_cluster_ids, kind="mergesort")
    cand_cluster_sorted = cand_cluster_ids[order]  # (Ncand,)
    cand_local_sorted = order

    unique_clusters, first_idx, counts = np.unique(
        cand_cluster_sorted,
        return_index=True,
        return_counts=True,
    )
    n_clusters = unique_clusters.size

    cluster_order = np.arange(n_clusters)
    rng.shuffle(cluster_order)

    selected_local_indices = []
    selected_count = 0

    base_k = int(np.ceil(csf * num_samples))
    base_k = max(1, base_k)

    for idx_cluster in cluster_order:
        if selected_count >= num_samples:
            break

        start = first_idx[idx_cluster]
        cnt = counts[idx_cluster]
        if cnt <= 0:
            continue

        locs = cand_local_sorted[start:start + cnt]  # 1D int array, len=cnt

        remain_global = num_samples - selected_count
        if remain_global <= 0:
            break

        target_k = min(base_k, remain_global)
        if target_k <= 0:
            continue

        if cnt >= target_k:
            chosen_local = rng.choice(locs, size=target_k, replace=False)
        else:
            need_extra = target_k - cnt

            chosen_list = locs.tolist()

            extra_local = rng.choice(locs, size=need_extra, replace=True)
            chosen_list.extend(extra_local.tolist())

            chosen_local = np.asarray(chosen_list, dtype=np.int64)

        selected_local_indices.extend(chosen_local.tolist())
        selected_count += target_k

    if selected_count < num_samples:
        need = num_samples - selected_count
        extra_local = rng.choice(np.arange(Ncand, dtype=np.int64), size=need, replace=True)
        selected_local_indices.extend(extra_local.tolist())
        selected_count += need

    selected_local_indices = np.asarray(selected_local_indices, dtype=np.int64)
    if selected_local_indices.size > num_samples:
        keep = rng.choice(selected_local_indices.size, size=num_samples, replace=False)
        selected_local_indices = selected_local_indices[keep]
    else:
        pass

    selected_global = candidates[selected_local_indices]  # (num_samples,)

    return selected_global.astype(np.int32)


def sample_queries(
        q_cluster_ids_multi: np.ndarray,
        num_samples: int,
        csf: float,
        rng: np.random.Generator,
        candidate_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    q_cluster_ids_multi = np.asarray(q_cluster_ids_multi, dtype=np.int32)
    if q_cluster_ids_multi.ndim != 2:
        raise ValueError(f"q_cluster_ids_multi must be 2D (Nq, K), got shape {q_cluster_ids_multi.shape}")
    Nq, K = q_cluster_ids_multi.shape

    if num_samples <= 0 or Nq == 0:
        return np.empty((0,), dtype=np.int32)

    if candidate_mask is None:
        candidate_mask = np.ones(Nq, dtype=bool)
    else:
        candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
        assert candidate_mask.shape[0] == Nq, "candidate_mask length must match Nq"

    candidate_q = np.nonzero(candidate_mask)[0]  # (Ncand_q,)
    Ncand_q = candidate_q.size

    if Ncand_q == 0:
        return np.empty((0,), dtype=np.int32)

    if Ncand_q <= num_samples:
        return candidate_q.copy().astype(np.int32)

    cluster_to_queries: Dict[int, List[int]] = {}

    for q in candidate_q:
        clusters_for_q = q_cluster_ids_multi[q]  # (K,)
        for c in clusters_for_q:
            c = int(c)
            if c not in cluster_to_queries:
                cluster_to_queries[c] = [q]
            else:
                cluster_to_queries[c].append(q)

    for c in cluster_to_queries:
        cluster_to_queries[c] = np.unique(
            np.asarray(cluster_to_queries[c], dtype=np.int32)
        )

    if not cluster_to_queries:
        return np.empty((0,), dtype=np.int32)

    clusters = list(cluster_to_queries.keys())
    rng.shuffle(clusters)

    selected_queries: List[int] = []

    selected_q_mask = np.zeros(Nq, dtype=bool)

    for c in clusters:
        if len(selected_queries) >= num_samples:
            break

        cand_qs = cluster_to_queries[c]

        if np.any(selected_q_mask):
            mask = ~selected_q_mask[cand_qs]
            cand_qs = cand_qs[mask]

        if cand_qs.size == 0:
            continue

        k = int(np.ceil(csf * cand_qs.size))
        k = max(1, k)
        k = min(k, num_samples - len(selected_queries), cand_qs.size)
        if k <= 0:
            continue

        chosen = rng.choice(cand_qs, size=k, replace=False)
        selected_queries.extend(chosen.tolist())
        selected_q_mask[chosen] = True

    selected_queries = np.asarray(selected_queries, dtype=np.int32)
    if selected_queries.size < num_samples:
        remaining = candidate_q[~selected_q_mask[candidate_q]]
        if remaining.size > 0:
            k = min(num_samples - selected_queries.size, remaining.size)
            extra = rng.choice(remaining, size=k, replace=False)
            selected_queries = np.concatenate([selected_queries, extra])

    if selected_queries.size > num_samples:
        keep_idx = rng.choice(selected_queries.size, size=num_samples, replace=False)
        selected_queries = selected_queries[keep_idx]

    return selected_queries.astype(np.int32)


def assign_query_clusters_by_centroids(Q, C, n_neighbors, metric="euclidean", use_gpu_if_available=True):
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
        _, inds = nn.kneighbors(Q)  # inds: (Nq, n_neighbors)
        inds = _to_np(inds)
    else:
        nn = NearestNeighbors_CPU(
            n_neighbors=n_neighbors,
            algorithm="brute",
            metric=metric,
            n_jobs=1,
        )
        nn.fit(C)
        _, inds = nn.kneighbors(Q)  # inds: (Nq, n_neighbors)

    inds = inds.astype(np.int32)

    if n_neighbors == 1:
        return inds[:, 0]
    else:
        return inds


def summarize_query_cluster_access(
        q_cluster_ids,
        sampled_q_idx,
        candidate_mask=None,
        n_clusters=None,
        normalize=True,
        compute_js=True,
):
    q_cluster_ids = np.asarray(q_cluster_ids, dtype=np.int32).ravel()
    sampled_q_idx = np.asarray(sampled_q_idx, dtype=np.int64).ravel()

    Nq = q_cluster_ids.shape[0]

    if n_clusters is None:
        n_clusters = int(q_cluster_ids.max()) + 1

    if candidate_mask is None:
        candidate_mask = np.ones(Nq, dtype=bool)
    else:
        candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
        assert candidate_mask.shape[0] == Nq, "candidate_mask length must match q_cluster_ids"

    base_candidates = np.nonzero(candidate_mask)[0]
    base_clusters = q_cluster_ids[base_candidates]

    orig_counts = np.bincount(base_clusters, minlength=n_clusters).astype(np.int64)

    sampled_clusters = q_cluster_ids[sampled_q_idx]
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


def _safe_js_divergence(p, q, eps=1e-12, normalize_to_01=False):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)

    sp = p.sum()
    sq = q.sum()
    if sp <= eps:
        p = np.ones_like(p) / max(len(p), 1)
    else:
        p = p / (sp + eps)
    if sq <= eps:
        q = np.ones_like(q) / max(len(q), 1)
    else:
        q = q / (sq + eps)

    m = 0.5 * (p + q)

    def _kl(a, b):
        a = np.clip(a, eps, None)
        b = np.clip(b, eps, None)
        return float(np.sum(a * (np.log(a) - np.log(b))))

    js = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    if normalize_to_01:
        js = js / np.log(2.0)
    return float(js)


def _tv_distance(p, q, eps=1e-12):
    """
    Total Variation distance: 0.5 * sum |p-q|, with p,q normalized.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)

    sp = p.sum()
    sq = q.sum()
    if sp <= eps:
        p = np.ones_like(p) / max(len(p), 1)
    else:
        p = p / (sp + eps)
    if sq <= eps:
        q = np.ones_like(q) / max(len(q), 1)
    else:
        q = q / (sq + eps)

    return float(0.5 * np.sum(np.abs(p - q)))


def compute_query_access_profile(Q, centroids, *, n_neighbors=1, n_clusters=None):
    q_assign = assign_query_clusters_by_centroids(Q, centroids, n_neighbors=n_neighbors)

    if n_clusters is None:
        n_clusters = int(centroids.shape[0])

    if q_assign.ndim == 1:
        counts = np.bincount(q_assign, minlength=n_clusters).astype(np.int64)
    else:
        flat = q_assign.reshape(-1)
        counts = np.bincount(flat, minlength=n_clusters).astype(np.int64)

    total = counts.sum()
    if total > 0:
        freq = counts.astype(np.float64) / float(total)
    else:
        freq = np.ones(n_clusters, dtype=np.float64) / max(n_clusters, 1)

    return q_assign, counts, freq


class WorkloadGenerator:

    def __init__(self, X_db, Q, C, cluster_ids, cfg, DC_probe, query_cluster_ids=None):
        self.X_db = np.asarray(X_db, dtype=np.float32)
        self.Q = np.asarray(Q, dtype=np.float32)
        self.C = np.asarray(C, dtype=np.float32)
        self.cluster_ids = np.asarray(cluster_ids, dtype=np.int32).ravel()
        self.n_neighbors = DC_probe

        # del X_db, Q, C, cluster_ids

        assert self.X_db.shape[0] == self.cluster_ids.shape[0], \
            "X_db and cluster_ids lengths do not match"

        self.Nb, self.dim = self.X_db.shape
        self.Nq = self.Q.shape[0]
        self.Nc = self.C.shape[0]

        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        if cfg.csf_q is not None:
            if query_cluster_ids is not None:
                self.q_cluster_ids = np.asarray(query_cluster_ids, dtype=np.int32).ravel()
                assert self.q_cluster_ids.shape[0] == self.Nq, "query cluster ID length must match query vectors"
            else:
                self.q_cluster_ids = assign_query_clusters_by_centroids(self.Q, self.C, self.n_neighbors)
        else:
            self.q_cluster_ids = None

        self.active_mask = np.zeros(self.Nb, dtype=bool)
        init_size = cfg.s0 if isinstance(cfg.s0, int) else int(round(cfg.s0 * self.Nb))
        init_size = max(0, min(init_size, self.Nb))
        init_ids = self.rng.choice(self.Nb, size=init_size, replace=False)
        self.active_mask[init_ids] = True
        self.initial_active_ids = init_ids

    def generate_round(self, round_id):
        cfg = self.cfg

        if cfg.update_base:
            n_insert, n_delete = compute_update_counts(cfg.su, cfg.rid)

            if n_delete > 0:
                delete_ids = sample_clustered_indices(
                    self.cluster_ids,
                    num_samples=n_delete,
                    csf=cfg.csf_u,
                    rng=self.rng,
                    candidate_mask=self.active_mask
                )
            else:
                delete_ids = np.empty((0,), dtype=np.int32)

            self.active_mask[delete_ids] = False

            if n_insert > 0:
                inactive_mask = ~self.active_mask
                insert_ids = sample_clustered_indices(
                    self.cluster_ids,
                    num_samples=n_insert,
                    csf=cfg.csf_u,
                    rng=self.rng,
                    candidate_mask=inactive_mask
                )
            else:
                insert_ids = np.empty((0,), dtype=np.int32)

            self.active_mask[insert_ids] = True
        else:
            n_insert, n_delete = 0, 0
            insert_ids = np.empty((0,), dtype=np.int64)
            delete_ids = np.empty((0,), dtype=np.int64)

        insert_vecs = self.X_db[insert_ids]
        delete_vecs = self.X_db[delete_ids]

        if cfg.rq <= 0:
            queries = self.Q.copy()
        else:
            n_queries = int(round(cfg.rq * self.Nq))

            if cfg.csf_q is None:
                q_idx = self.rng.choice(self.Nq, size=n_queries, replace=True)
            else:
                q_idx = sample_clustered_indices_for_query(self.q_cluster_ids, num_samples=n_queries,
                                                           csf=cfg.csf_q, rng=self.rng, candidate_mask=None)
            queries = self.Q[q_idx]

            stats = summarize_query_cluster_access(
                q_cluster_ids=self.q_cluster_ids,
                sampled_q_idx=q_idx,
                candidate_mask=None,
                n_clusters=self.Nc,
                normalize=True,
                compute_js=True,
            )

            print("orig_counts per cluster:", stats["orig_counts"])
            print("sampled_counts per cluster:", stats["sampled_counts"])
            print("JS divergence between pre/post distributions:", stats["js_divergence"])

        active_ids = np.nonzero(self.active_mask)[0].copy()

        return {
            "round": round_id,
            "insert_ids": insert_ids,
            "delete_ids": delete_ids,
            "insert_vecs": insert_vecs,
            "delete_vecs": delete_vecs,
            "queries": queries,
            "active_ids": active_ids,
        }



def generate_base_versions_bd_change(
        X_db: np.ndarray,
        cluster_ids: np.ndarray,
        *,
        init_ratio: float,
        extra_ratios: List[float],
        csf_list: List[float],
        seed_init: int,
        seed_list: List[int],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    X_db = np.asarray(X_db, dtype=np.float32)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int32).ravel()
    Nb = X_db.shape[0]
    assert cluster_ids.shape[0] == Nb, "cluster_ids length must match X_db rows"

    assert len(extra_ratios) == len(csf_list) == len(seed_list), \
        "extra_ratios, csf_list, seed_list must have the same length"

    rng_init = np.random.default_rng(seed_init)
    init_size = int(round(init_ratio * Nb))
    init_size = max(0, min(init_size, Nb))
    init_ids = rng_init.choice(Nb, size=init_size, replace=False).astype(np.int32)

    init_mask = np.zeros(Nb, dtype=bool)
    init_mask[init_ids] = True
    remaining_mask = ~init_mask
    remaining_count = int(remaining_mask.sum())

    version_ids_list: List[np.ndarray] = []
    for i, (extra_ratio, csf, seed_round) in enumerate(zip(extra_ratios, csf_list, seed_list)):
        rng = np.random.default_rng(seed_round)

        n_extra = int(round(extra_ratio * Nb))
        n_extra = max(0, min(n_extra, remaining_count))

        extra_ids = sample_clustered_indices(
            cluster_ids=cluster_ids,
            num_samples=n_extra,
            csf=csf,
            rng=rng,
            candidate_mask=remaining_mask,
        )

        v_ids = np.concatenate([init_ids, extra_ids]).astype(np.int32)
        v_ids = np.unique(v_ids)
        v_ids.sort()

        version_ids_list.append(v_ids)

    return init_ids, version_ids_list


def make_init_ids(Nb: int, init_ratio: float, seed_init: int) -> np.ndarray:
    rng0 = np.random.default_rng(seed_init)
    init_size = int(round(init_ratio * Nb))
    init_size = max(0, min(init_size, Nb))
    init_ids = rng0.choice(Nb, size=init_size, replace=False).astype(np.int32)
    init_ids.sort()
    return init_ids


def iter_incremental_insert_base_ids_from_init(
        cluster_ids: np.ndarray,
        *,
        Nb: int,
        init_ids: np.ndarray,
        delta_ratio: float,
        num_rounds: int,
        csf_list: list,
        seed_round_list: list,
):
    cluster_ids = np.asarray(cluster_ids, dtype=np.int32).ravel()
    assert cluster_ids.shape[0] == Nb
    init_ids = np.asarray(init_ids, dtype=np.int32).ravel()
    assert len(csf_list) == num_rounds
    assert len(seed_round_list) == num_rounds

    active_mask = np.zeros(Nb, dtype=bool)
    active_mask[init_ids] = True

    delta_target = int(round(delta_ratio * Nb))
    delta_target = max(0, delta_target)

    for r in range(num_rounds):
        rng = np.random.default_rng(seed_round_list[r])
        csf = float(csf_list[r])

        remaining_mask = ~active_mask
        remaining_count = int(remaining_mask.sum())

        if remaining_count == 0 or delta_target == 0:
            v_ids = np.nonzero(active_mask)[0].astype(np.int32)
            v_ids.sort()
            insert_ids = np.empty((0,), dtype=np.int32)
            yield r + 1, v_ids, insert_ids
            continue

        n_insert = min(delta_target, remaining_count)

        insert_ids = sample_clustered_indices(
            cluster_ids=cluster_ids,
            num_samples=n_insert,
            csf=csf,
            rng=rng,
            candidate_mask=remaining_mask,
        )
        active_mask[insert_ids] = True

        v_ids = np.nonzero(active_mask)[0].astype(np.int32)
        v_ids.sort()
        insert_ids = insert_ids.astype(np.int32)
        insert_ids.sort()
        yield r + 1, v_ids, insert_ids


def select_cfg(mode, Nb, s0=0.1, su_ratio=0.05, rid=np.inf, csf_u=1.0, rq=1.0, csf_q=0.3, seed=42):
    if mode == 'qd_change':
        cfg = WorkloadConfig(
            s0=1.0,
            su=int(su_ratio * Nb),
            rid=rid,
            csf_u=csf_u,
            rq=rq,
            update_base=False,
            csf_q=csf_q,
            seed=seed
        )
    elif mode == 'bd_change':
        cfg = WorkloadConfig(
            s0=s0,
            su=int(su_ratio * Nb),
            rid=rid,
            csf_u=csf_u,
            rq=0.0,
            update_base=True,
            csf_q=None,
            seed=seed
        )
    elif mode == 'mixed_change':
        cfg = WorkloadConfig(
            s0=s0,
            su=int(su_ratio * Nb),
            rid=rid,
            csf_u=csf_u,
            rq=rq,
            update_base=True,
            csf_q=csf_q,
            seed=seed
        )

    return cfg


if __name__ == "__main__":
    random.seed(42)
    updation_rounds = 5

    dataset_name = 'msong'
    cluster_num = 4096

    root_dataset_dir = './data/{}'.format(dataset_name)

    mode = 'qd_change'

    base_path = os.path.join(root_dataset_dir, '{}_base.fvecs'.format(dataset_name))
    query_path = os.path.join(root_dataset_dir, '{}_query.fvecs'.format(dataset_name))
    centroids_path = os.path.join(root_dataset_dir, '{}_centroids_{}.fvecs'.format(dataset_name, cluster_num))
    clusterids_path = os.path.join(root_dataset_dir, '{}_clusterids_{}.ivecs'.format(dataset_name, cluster_num))

    csf_q_list = [0.005, 0.01, 0.02, 0.05, 0.1, 0.8] # for msong dataset
                                                     # [0.03, 0.06, 0.1, 0.2, 0.5, 1], for GIST dataset

    seed_list = random.sample(range(1, 501), len(csf_q_list))

    if mode == 'qd_change':
        X_db = read_fvecs(base_path, None)
        C = read_fvecs(centroids_path, None)
        cluster_ids = read_ivecs(clusterids_path)
        cluster_ids = np.asarray(cluster_ids).reshape(-1)

        Nb = X_db.shape[0]

        for i, seed in tqdm(enumerate(seed_list), total=len(seed_list)):
            csf_q = csf_q_list[i]
            cfg = select_cfg(mode, Nb, s0=0.1, su_ratio=0.05, rid=np.inf, csf_u=1.0, rq=1.0, csf_q=csf_q, seed=seed)

            Q = read_fvecs(query_path, None)

            workloadGenerator = WorkloadGenerator(X_db, Q, C, cluster_ids, cfg, 1, query_cluster_ids=None)

            workload = workloadGenerator.generate_round(i)
            new_queruies = workload["queries"]

            new_query_path = os.path.join(root_dataset_dir, '{}_query_{}_V{}.fvecs'.format(dataset_name, mode, i + 1))
            save_fvecs(new_queruies, new_query_path)

            new_groundtruth_path = os.path.join(root_dataset_dir,
                                                '{}_groundtruth_{}_V{}.ivecs'.format(dataset_name, mode, i + 1))
            task = (dataset_name, base_path, new_query_path, new_groundtruth_path)
            process_search(task)