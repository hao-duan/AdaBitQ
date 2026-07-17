# -*- coding: utf-8 -*-
import os
import subprocess
from typing import Any, Dict, Tuple, Iterable, Iterator, Sequence, Optional, List, Union, overload
import numpy as np
import pandas as pd
import re

try:
    import cupy as cp
    from cuml.neighbors import NearestNeighbors as NearestNeighbors_GPU
    _HAS_CUPY = True
    GPU_AVAILABLE = True
except Exception:
    from sklearn.neighbors import NearestNeighbors as NearestNeighbors_CPU
    _HAS_CUPY = False
    GPU_AVAILABLE = False
    cp = None

from scipy.sparse import coo_matrix, csr_matrix
from tqdm import tqdm
import time
import json
from pathlib import Path
import warnings

from utils_python.data_rw import read_fvecs, read_ivecs, memmap_fvecs

Array = Union[np.ndarray, "cp.ndarray"]
Key = Tuple[int, int]  # (qi, g)

def _to_cp(x: np.ndarray) -> Array:
    if GPU_AVAILABLE:
        return cp.asarray(x)
    return x

def _to_np(x: Array) -> np.ndarray:
    if GPU_AVAILABLE and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return x

def _cleanup_gpu_memory():
    if not _HAS_CUPY:
        return
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        cp.cuda.Device().synchronize()
    except Exception:
        pass


def _is_gpu_oom_error(e: Exception) -> bool:
    if isinstance(e, MemoryError):
        return True

    if _HAS_CUPY:
        try:
            if isinstance(e, cp.cuda.memory.OutOfMemoryError):
                return True
        except Exception:
            pass

    msg = str(e).lower()
    oom_keywords = [
        "out of memory",
        "out_of_memory",
        "cudaerrormemoryallocation",
        "failed to allocate",
        "std::bad_alloc",
    ]
    return any(k in msg for k in oom_keywords)

def get_stats(data):
    print(f"Mean: {np.mean(data):.6f}")
    print(f"Median: {np.median(data):.6f}")
    print(f"Standard deviation: {np.std(data):.6f}")
    print(f"Variance: {np.var(data):.6f}")
    print(f"Minimum: {np.min(data):.6f}")
    print(f"Maximum: {np.max(data):.6f}")

    percentiles = np.percentile(data, [25, 50, 75, 90, 95, 99])
    print(f"25%  percentile: {percentiles[0]:.6f}")
    print(f"75%  percentile: {percentiles[2]:.6f}")
    print(f"90%  percentile: {percentiles[3]:.6f}")
    print(f"95%  percentile: {percentiles[4]:.6f}")
    print(f"99%  percentile: {percentiles[5]:.6f}")

'''
'''
def create_index_by_bit(dataset_name, cluster_num):
    bits = [1,2,3,4,5,6,7,8,9]
    for bit in bits:
        index_path = f"./data/{dataset_name}/ivf_{cluster_num}_{str(bit)}.index"
        if not os.path.exists(index_path):
            cmd = ["./bin/ivf_rabitq_indexing",
                      f"./data/{dataset_name}/{dataset_name}_base.fvecs",
                      f"./data/{dataset_name}/{dataset_name}_centroids_{cluster_num}.fvecs",
                      f"./data/{dataset_name}/{dataset_name}_clusterids_{cluster_num}.ivecs",
                      str(bit),
                      index_path]

            subprocess.run(cmd, check=True)

'''
'''


def find_target_nprobe(dataset_name, cluster_num, nprobes, query_record_path=None):
    if query_record_path == None:
        query_record_path = f"./data/{dataset_name}/find_nprobe_verify_query_record.csv"
    if not os.path.exists(query_record_path):
        cmd = ["./bin/ivf_rabitq_querying_find_nprobe",
               f"./data/{dataset_name}/ivf_{cluster_num}_8.index",
               f"./data/{dataset_name}/{dataset_name}_query.fvecs",
               f"./data/{dataset_name}/{dataset_name}_groundtruth.ivecs",
               query_record_path,
               "bit_8", "0.99", "2"]
        subprocess.run(cmd, check=True)

    df = pd.read_csv(query_record_path)
    best_nprobe = df.loc[0, "nprobe"]

    target_nprobe = None
    sub_nprobe_list = []

    for idx, val in enumerate(nprobes):
        if val >= best_nprobe:
            target_nprobe = val
            sub_nprobe_list = nprobes[:idx + 1]
            break
    else:
        raise ValueError("nprobes does not contain any element >= nprobe_value")

    return target_nprobe, sub_nprobe_list

def topnprobe_by_centers_old(Q: np.ndarray, C: np.ndarray, nprobe_t: int,
                         metric="euclidean", return_dists_nprobe_plus1: bool = False
                         ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    Nq, Nc = Q.shape[0], C.shape[0]
    k_needed = min(Nc, nprobe_t + 1) if return_dists_nprobe_plus1 else min(Nc, nprobe_t)

    if GPU_AVAILABLE:
        nn = NearestNeighbors_GPU(n_neighbors=k_needed, algorithm="brute", metric=metric)
        nn.fit(C)
        dists, inds = nn.kneighbors(Q)  # (Nq, k_needed)
        inds = _to_np(inds)
        dists = _to_np(dists)
    else:
        nn = NearestNeighbors_CPU(n_neighbors=k_needed, algorithm="brute", metric=metric, n_jobs=-1)
        nn.fit(C)
        dists, inds = nn.kneighbors(Q)  # (Nq, k_needed)

    topn = inds[:, :min(nprobe_t, inds.shape[1])]
    if return_dists_nprobe_plus1 and inds.shape[1] >= nprobe_t + 1:
        d_n = dists[:, nprobe_t - 1]
        d_np1 = dists[:, nprobe_t]
        return topn, np.stack([d_n, d_np1], axis=1)
    else:
        return topn, None
def topnprobe_by_centers(
    Q: np.ndarray,
    C: np.ndarray,
    nprobe_t: int,
    metric="euclidean",
    return_dists_nprobe_plus1: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    Nq = Q.shape[0]
    Nc = C.shape[0]

    if Nq == 0 or Nc == 0 or nprobe_t <= 0:
        return np.empty((Nq, 0), dtype=np.int64), None

    k_base = int(nprobe_t)
    k_needed = k_base + 1 if return_dists_nprobe_plus1 else k_base
    k_needed = min(Nc, k_needed)

    if GPU_AVAILABLE:
        nn = NearestNeighbors_GPU(
            n_neighbors=k_needed,
            algorithm="brute",
            metric=metric
        )
        nn.fit(C)
        dists, inds = nn.kneighbors(Q)
        inds = _to_np(inds)
        dists = _to_np(dists)
    else:
        nn = NearestNeighbors_CPU(
            n_neighbors=k_needed,
            algorithm="brute",
            metric=metric,
            n_jobs=-1
        )
        nn.fit(C)
        dists, inds = nn.kneighbors(Q)

    top_width = min(nprobe_t, inds.shape[1])
    topn = inds[:, :top_width]

    if return_dists_nprobe_plus1 and inds.shape[1] >= nprobe_t + 1:
        d_n = dists[:, nprobe_t - 1]
        d_np1 = dists[:, nprobe_t]
        return topn, np.stack((d_n, d_np1), axis=1)

    return topn, None

def build_p_probe_old(topn_idx: np.ndarray, Nc: int, Nq: int) -> csr_matrix:
    if Nq == 0 or Nc == 0 or topn_idx.size == 0:
        return csr_matrix((Nq, Nc), dtype=np.int32)

    rows = np.repeat(np.arange(Nq, dtype=np.int32), topn_idx.shape[1])
    cols = topn_idx.reshape(-1).astype(np.int32, copy=False)

    data = np.ones_like(cols, dtype=np.int32)

    access_csr = coo_matrix((data, (rows, cols)), shape=(Nq, Nc)).tocsr()
    access_csr.sum_duplicates()

    return access_csr

def build_p_probe(topn_idx: np.ndarray, Nc: int, Nq: int) -> csr_matrix:
    if Nq == 0 or Nc == 0 or topn_idx.size == 0:
        return csr_matrix((Nq, Nc), dtype=np.int32)

    topn_idx = np.asarray(topn_idx)
    width = topn_idx.shape[1]

    indices = topn_idx.reshape(-1).astype(np.int32, copy=False)
    data = np.ones(indices.shape[0], dtype=np.int32)
    indptr = np.arange(0, (Nq + 1) * width, width, dtype=np.int64)

    access_csr = csr_matrix(
        (data, indices, indptr),
        shape=(Nq, Nc),
        dtype=np.int32
    )
    access_csr.sum_duplicates()

    return access_csr

def group_indices_by_cluster(cluster_ids: np.ndarray, Nc: int
                             ) -> Tuple[List[np.ndarray], np.ndarray]:
    if Nc == 0:
        return [], np.array([], dtype=np.int64)

    cluster_ids = np.asarray(cluster_ids)
    if not np.issubdtype(cluster_ids.dtype, np.integer):
        cluster_ids = cluster_ids.astype(np.int64, copy=False)

    counts = np.bincount(cluster_ids, minlength=Nc)
    order = np.argsort(cluster_ids, kind="stable")

    splits = np.cumsum(counts)[:-1]
    parts = np.split(order, splits)

    clusters = parts
    return clusters, counts

def build_g2qs_from_topn(topn_idx: np.ndarray, Nc: Optional[int] = None) -> Dict[int, np.ndarray]:
    topn_idx = np.asarray(topn_idx)
    if topn_idx.size == 0:
        return {}

    Nq, width = topn_idx.shape

    qs = np.repeat(np.arange(Nq, dtype=np.int64), width)
    gs = topn_idx.reshape(-1).astype(np.int64, copy=False)

    if Nc is not None:
        valid = (gs >= 0) & (gs < Nc)
        if not np.all(valid):
            qs = qs[valid]
            gs = gs[valid]

    order = np.argsort(gs, kind="stable")
    gs_sorted = gs[order]
    qs_sorted = qs[order]

    unique_g, starts = np.unique(gs_sorted, return_index=True)
    ends = np.r_[starts[1:], gs_sorted.size]

    return {
        int(g): qs_sorted[s:e]
        for g, s, e in zip(unique_g, starts, ends)
    }

def _compute_true_dists_with_ids_for_probed_backend(
    Q: np.ndarray,
    X_db: np.ndarray,
    groups: List[np.ndarray],
    topn_idx: np.ndarray,
    *,
    topK: int = 100,
    q_batch: int = 64,
    dtype: Union[np.dtype, str] = np.float64,
    index_dtype: Union[np.dtype, str] = np.int64,
    backend: str = "gpu",   # "gpu" or "cpu"
) -> Tuple[
    Dict[Tuple[int, int], np.ndarray],
    Dict[Tuple[int, int], np.ndarray],
]:

    if backend not in ("gpu", "cpu"):
        raise ValueError(f"backend must be 'gpu' or 'cpu', got {backend}")

    use_gpu = (backend == "gpu")
    if use_gpu and not _HAS_CUPY:
        raise RuntimeError("backend='gpu' but CuPy is not available.")

    xp = cp if use_gpu else np

    topn_host = np.asarray(topn_idx, dtype=index_dtype)

    if use_gpu:
        Qx = cp.asarray(Q, dtype=np.float32)
        Xx = cp.asarray(X_db, dtype=np.float32)
        groups_idx = [cp.asarray(g, dtype=index_dtype) for g in groups]
    else:
        Qx = np.asarray(Q, dtype=np.float32)
        Xx = np.asarray(X_db, dtype=np.float32)
        groups_idx = [np.asarray(g, dtype=index_dtype) for g in groups]

    # q_norm2: (Nq,), x_norm2: (N,)
    q_norm2 = xp.einsum("ij,ij->i", Qx, Qx).astype(dtype, copy=False)
    x_norm2 = xp.einsum("ij,ij->i", Xx, Xx).astype(dtype, copy=False)

    Nq = int(Qx.shape[0])

    g2qs = build_g2qs_from_topn(topn_host, Nc=len(groups))

    use_fixed_M = isinstance(topK, (int, np.integer)) and (topK is not None) and (topK > 0)

    if use_fixed_M:
        P = sum(len(v) for v in g2qs.values())
        dists_all = xp.empty((P, topK), dtype=dtype)
        ids_all   = xp.empty((P, topK), dtype=index_dtype)
        pair_qi   = xp.empty((P,), dtype=index_dtype)
        pair_g    = xp.empty((P,), dtype=index_dtype)
        write_ptr = 0
    else:
        true_dists_qg_dev: Dict[Tuple[int, int], object] = {}
        idx_true_qg_dev:   Dict[Tuple[int, int], object] = {}

    for g, q_list in g2qs.items():
        idx_global = groups_idx[g]
        Ng = int(idx_global.size)
        if Ng == 0:
            continue

        Xg = Xx[idx_global]            # (Ng, D)
        xg_norm2 = x_norm2[idx_global] # (Ng,)

        q_list_arr = xp.asarray(q_list, dtype=index_dtype)

        for s in range(0, int(q_list_arr.size), q_batch):
            q_ids_arr = q_list_arr[s:s + q_batch]   # (B,)
            B = int(q_ids_arr.size)
            if B == 0:
                continue

            Qb = Qx[q_ids_arr]            # (B, D)
            qb_norm2 = q_norm2[q_ids_arr] # (B,)

            dot = Xg @ Qb.T
            D2 = xg_norm2[:, None] + qb_norm2[None, :] - (2.0 * dot)
            del dot

            if use_fixed_M and Ng > topK:
                sel = xp.argpartition(D2, topK - 1, axis=0)[:topK, :]  # (topK, B)
                D2_top = xp.take_along_axis(D2, sel, axis=0)
                ord_idx = xp.argsort(D2_top, axis=0)
                D2_sorted = xp.take_along_axis(D2_top, ord_idx, axis=0)
                sel_sorted = xp.take_along_axis(sel, ord_idx, axis=0)
                block_idx = idx_global[sel_sorted]  # (topK, B)
                block_dist2 = D2_sorted
                del sel, D2_top, ord_idx, D2_sorted, sel_sorted
            else:
                ord_idx_all = xp.argsort(D2, axis=0)              # (Ng, B)
                block_dist2 = xp.take_along_axis(D2, ord_idx_all, axis=0)
                block_idx = idx_global[ord_idx_all]
                del ord_idx_all

            del D2

            xp.maximum(block_dist2, 0, out=block_dist2)
            block_dist = block_dist2
            del block_dist2

            if use_fixed_M:
                if block_dist.shape[0] > topK:
                    block_dist = block_dist[:topK, :]
                    block_idx = block_idx[:topK, :]
                elif block_dist.shape[0] < topK:
                    Mcur = int(block_dist.shape[0])
                    pad_dist = xp.full((topK, block_dist.shape[1]), xp.inf, dtype=block_dist.dtype)
                    pad_idx = xp.full((topK, block_dist.shape[1]), -1, dtype=block_idx.dtype)
                    pad_dist[:Mcur, :] = block_dist
                    pad_idx[:Mcur, :] = block_idx
                    block_dist, block_idx = pad_dist, pad_idx

                dists_all[write_ptr:write_ptr + B, :] = block_dist.T
                ids_all[write_ptr:write_ptr + B, :] = block_idx.T
                pair_qi[write_ptr:write_ptr + B] = q_ids_arr
                pair_g[write_ptr:write_ptr + B] = g
                write_ptr += B
            else:
                if use_gpu:
                    q_ids_host = cp.asnumpy(q_ids_arr)
                    bd = cp.asnumpy(block_dist)   # (L, B)
                    bi = cp.asnumpy(block_idx).astype(np.int32, copy=False)
                else:
                    q_ids_host = np.asarray(q_ids_arr)
                    bd = np.asarray(block_dist)
                    bi = np.asarray(block_idx).astype(np.int32, copy=False)

                for j, qi in enumerate(q_ids_host):
                    dcol = bd[:, j]
                    icol = bi[:, j]

                    mask = np.isfinite(dcol >= 0) & (icol != -1)

                    if mask.any():
                        dcol = dcol[mask]
                        icol = icol[mask]
                    else:
                        dcol = dcol[:0]
                        icol = icol[:0]

                    true_dists_qg_dev[(int(qi), int(g))] = np.asarray(dcol, dtype=dtype)
                    idx_true_qg_dev[(int(qi), int(g))] = np.asarray(icol, dtype=np.int32)

            del block_dist, block_idx

        del Xg, xg_norm2

    if use_fixed_M:
        P_eff = write_ptr

        if use_gpu:
            d_cpu = cp.asnumpy(dists_all[:P_eff])
            id_cpu = cp.asnumpy(ids_all[:P_eff]).astype(np.int32, copy=False)
            qi_cpu = cp.asnumpy(pair_qi[:P_eff]).astype(np.int32, copy=False)
            g_cpu = cp.asnumpy(pair_g[:P_eff]).astype(np.int32, copy=False)
        else:
            d_cpu = np.asarray(dists_all[:P_eff])
            id_cpu = np.asarray(ids_all[:P_eff]).astype(np.int32, copy=False)
            qi_cpu = np.asarray(pair_qi[:P_eff]).astype(np.int32, copy=False)
            g_cpu = np.asarray(pair_g[:P_eff]).astype(np.int32, copy=False)

        true_dists_qg: Dict[Tuple[int, int], np.ndarray] = {}
        idx_true_qg: Dict[Tuple[int, int], np.ndarray] = {}

        for i in range(P_eff):
            key = (int(qi_cpu[i]), int(g_cpu[i]))
            drow = d_cpu[i]
            irow = id_cpu[i]

            mask = np.isfinite(drow >= 0) & (irow != -1)

            if mask.any():
                drow = drow[mask]
                irow = irow[mask]
            else:
                drow = drow[:0]
                irow = irow[:0]

            true_dists_qg[key] = np.asarray(drow, dtype=dtype)
            idx_true_qg[key] = np.asarray(irow, dtype=np.int32)

    else:
        true_dists_qg = {
            (qi, g): np.asarray(v, dtype=dtype)
            for (qi, g), v in true_dists_qg_dev.items()
        }
        idx_true_qg = {
            (qi, g): np.asarray(v, dtype=np.int32)
            for (qi, g), v in idx_true_qg_dev.items()
        }

    for key, d in true_dists_qg.items():
        assert d.size > 0, f"Empty result for {key}; check data finiteness or group indices."
        assert d.size == idx_true_qg[key].size, f"Size mismatch at {key}"

    return true_dists_qg, idx_true_qg

def compute_true_dists_with_ids_for_probed(
    Q: np.ndarray,
    X_db: np.ndarray,
    groups: List[np.ndarray],
    topn_idx: np.ndarray,
    *,
    topK: int = 100,
    q_batch: int = 64,
    dtype: Union[np.dtype, str] = np.float64,
    index_dtype: Union[np.dtype, str] = np.int64,
    prefer_gpu: bool = True,
) -> Tuple[
    Dict[Tuple[int, int], np.ndarray],
    Dict[Tuple[int, int], np.ndarray],
]:

    if prefer_gpu and _HAS_CUPY:
        try:
            true_dists_qg, idx_true_qg = _compute_true_dists_with_ids_for_probed_backend(
                                            Q=Q, X_db=X_db, groups=groups, topn_idx=topn_idx, topK=topK,
                                            q_batch=q_batch, dtype=dtype, index_dtype=index_dtype, backend="gpu")
            return true_dists_qg, idx_true_qg
        except Exception as e:
            if _is_gpu_oom_error(e):
                warnings.warn(
                    f"[compute_true_dists_with_ids_for_probed] GPU OOM detected, "
                    f"falling back to CPU. Original error: {repr(e)}"
                )
                _cleanup_gpu_memory()
            else:
                raise

    # CPU fallback
    true_dists_qg, idx_true_qg = _compute_true_dists_with_ids_for_probed_backend(
                                    Q=Q, X_db=X_db, groups=groups, topn_idx=topn_idx, topK=topK,
                                    q_batch=q_batch, dtype=dtype, index_dtype=index_dtype, backend="cpu")
    return true_dists_qg, idx_true_qg

def compute_quantization_dists_by_bit(dataset_name, cluster_num, idx_true_qg_path, quantization_dists_qg_dir):
     quantization_dist_cmd = ["./bin/ivf_rabitq_calculate_quantization_dist",
                              "./data/{}/{}_query.fvecs".format(dataset_name, dataset_name),
                              idx_true_qg_path,
                              f"./data/{dataset_name}/ivf_{cluster_num}_{{bit}}.index",
                              quantization_dists_qg_dir,
                              "[1,2,3,4,5,6,7,8,9]"
                              ]
     print(' '.join(quantization_dist_cmd))
     subprocess.run(quantization_dist_cmd, check=True)

def clean_true_and_quant_across_bits(
    true_dists_qg: Dict[Key, np.ndarray],
    quantization_dists_qg_by_bit: Dict[int, Dict[Key, np.ndarray]],
    *,
    bits: Optional[Iterable[int]] = None,
    nan_only: bool = False,
    in_place: bool = True,
) -> Tuple[Dict[Key, np.ndarray], Dict[int, Dict[Key, np.ndarray]]]:

    def as_1d_array(x):
        if x is None:
            return None
        return np.asarray(x).ravel()

    if bits is None:
        bits = sorted(quantization_dists_qg_by_bit.keys())
    else:
        bits = list(bits)

    if in_place:
        t_out = true_dists_qg
        q_out = quantization_dists_qg_by_bit
        for b in bits:
            q_out.setdefault(b, {})
    else:
        t_out = {
            k: as_1d_array(v).copy()
            for k, v in true_dists_qg.items()
        }
        q_out = {
            b: {
                k: as_1d_array(v).copy()
                for k, v in quantization_dists_qg_by_bit.get(b, {}).items()
            }
            for b in bits
        }

    keys_all = set(t_out.keys())
    for b in bits:
        keys_all.update(q_out[b].keys())

    check_bad = np.isnan if nan_only else lambda x: ~np.isfinite(x)

    for key in keys_all:
        t = as_1d_array(t_out.get(key, None))
        has_true = t is not None

        arrays = []
        if has_true:
            arrays.append(t)

        q_views = []
        for b in bits:
            qb = as_1d_array(q_out[b].get(key, None))
            q_views.append(qb)
            if qb is not None:
                arrays.append(qb)

        if not arrays:
            continue

        m = min(a.size for a in arrays)

        if m <= 0:
            if has_true:
                t_out[key] = t[:0]
            for i, b in enumerate(bits):
                qb = q_views[i]
                if qb is not None:
                    q_out[b][key] = qb[:0]
            continue

        bad_any = np.zeros(m, dtype=bool)

        for a in arrays:
            bad_any |= check_bad(a[:m])

        if not bad_any.any():
            if has_true and t.size != m:
                t_out[key] = t[:m]

            for i, b in enumerate(bits):
                qb = q_views[i]
                if qb is not None and qb.size != m:
                    q_out[b][key] = qb[:m]

            continue

        good = ~bad_any

        if has_true:
            t_out[key] = t[:m][good]

        for i, b in enumerate(bits):
            qb = q_views[i]
            if qb is not None:
                q_out[b][key] = qb[:m][good]

    return t_out, q_out

def compute_dist_errors_by_bit(
    true_dists_qg: Dict[Key, np.ndarray],
    dists_qg_bi: Dict[int, Dict[Key, np.ndarray]],
    *,
    bits: Optional[Iterable[int]] = None,
    clip_max_abs_err: Optional[float] = None,
    compute_dtype: np.dtype = np.float32,
    out_dtype: np.dtype = np.float32,
    rows_per_batch: int = 8192,
) -> Dict[int, Dict[Key, float]]:

    true_arr_cache: Dict[Key, np.ndarray] = {
        k: np.asarray(v, dtype=compute_dtype).ravel()
        for k, v in true_dists_qg.items()
    }

    true_len: Dict[Key, int] = {
        k: int(v.size)
        for k, v in true_arr_cache.items()
    }

    if bits is None:
        bits = sorted(list(dists_qg_bi.keys()))
    bits = list(bits)

    clip_val = None if clip_max_abs_err is None else float(clip_max_abs_err)

    out_all: Dict[int, Dict[Key, float]] = {}

    for b in tqdm(bits, total=len(bits)):
        approx_dict = dists_qg_bi.get(b, {})
        if not approx_dict:
            out_all[b] = {}
            continue

        approx_arr_cache = {
            k: np.asarray(v, dtype=compute_dtype).ravel()
            for k, v in approx_dict.items()
        }

        keys = list(set(true_arr_cache.keys()).intersection(approx_arr_cache.keys()))
        if not keys:
            out_all[b] = {}
            continue

        buckets_by_len: Dict[int, List[Key]] = {}
        for key in keys:
            m = min(true_len[key], int(approx_arr_cache[key].size))
            if m > 0:
                buckets_by_len.setdefault(m, []).append(key)

        out_b: Dict[Key, float] = {}

        for m, keys_m in buckets_by_len.items():
            inv_m = 1.0 / float(m)
            for s in range(0, len(keys_m), rows_per_batch):
                sub = keys_m[s:s + rows_per_batch]
                K = len(sub)

                true_flat_h   = np.empty(K * m, dtype=compute_dtype)
                approx_flat_h = np.empty(K * m, dtype=compute_dtype)

                w = 0
                for key in sub:
                    ta = true_arr_cache[key]
                    aa = approx_arr_cache[key]
                    true_flat_h[w:w + m] = ta[:m]
                    approx_flat_h[w:w + m] = aa[:m]
                    w += m

                true_flat_d   = cp.asarray(true_flat_h,   dtype=compute_dtype)
                approx_flat_d = cp.asarray(approx_flat_h, dtype=compute_dtype)

                approx_flat_d -= true_flat_d
                cp.abs(approx_flat_d, out=approx_flat_d)

                eps = compute_dtype(1e-6)
                approx_flat_d /= (true_flat_d + eps)

                if clip_val is not None:
                    cp.minimum(approx_flat_d, compute_dtype(clip_val), out=approx_flat_d)

                err_sum = cp.sum(approx_flat_d.reshape(K, m), axis=1)  # (K,)
                mu = err_sum * compute_dtype(inv_m)                    # (K,)

                mu_h = cp.asnumpy(mu).astype(out_dtype, copy=False)
                for i, key in enumerate(sub):
                    out_b[key] = float(mu_h[i])

                del true_flat_d, approx_flat_d, err_sum, mu

                del true_flat_h, approx_flat_h

        out_all[b] = out_b

    return out_all

def compute_probe_data_by_bit(dataset_name, cluster_num, probe_query_nprobes):
    probe_query_nprobes_str = '[' + ', '.join(str(x) for x in probe_query_nprobes) + ']'

    query_record_path = "./data/{}/probe_query_record.csv".format(dataset_name)
    if not os.path.exists(query_record_path):
        cmd = ["./bin/ivf_rabitq_querying_probe",
               "./data/{}/ivf_{}_(bit).index".format(dataset_name, cluster_num),
               "./data/{}/{}_query.fvecs".format(dataset_name, dataset_name),
               "./data/{}/{}_groundtruth.ivecs".format(dataset_name, dataset_name),
               query_record_path,
               "./data/{}/{}_clusters_DCC_by_bit/DCC".format(dataset_name, dataset_name),
               probe_query_nprobes_str,
               "[1,2,3,4,5,6,7,8,9]",
               "true"]
        subprocess.run(cmd, check=True)

def build_all_stats(Q, C, X_db, cluster_ids, dataset_name, cluster_num, idx_true_qg_path, quantization_dists_qg_dir,
                    topK: int = 128, q_batch: int = 1024, metric = "euclidean"):

    Nq, Nc = Q.shape[0], C.shape[0]

    print('---------- Build quantized indexes for each bit ----------')
    t1 = time.time()
    create_index_by_bit(dataset_name, cluster_num)
    t2 = time.time()

    print('---------- Find probes for cluster distance-error computation and the nprobe list for probe queries ----------')
    DC_nprobe, probe_query_nprobes = find_target_nprobe(dataset_name, cluster_num, all_nprobes)
    t3 = time.time()

    print('---------- Compute and sort distances between query vectors and centroids ----------')
    topn_idx, _ = topnprobe_by_centers(Q, C, DC_nprobe, metric)
    t4 = time.time()

    print('---------- Compute p_probe ----------')
    p_probe_csr = build_p_probe(topn_idx, Nc=Nc, Nq=Nq)
    t5 = time.time()

    print('---------- Compute true_dists_qg ----------')
    groups, cluster_counts = group_indices_by_cluster(cluster_ids, Nc)
    t6 = time.time()

    true_dists_qg, idx_true_qg = compute_true_dists_with_ids_for_probed(Q, X_db, groups, topn_idx, topK=topK, q_batch = q_batch)
    t7 = time.time()

    print('---------- Compute quantized distances for each bit and record timing ----------')
    save_idx_true_qg_npz(idx_true_qg_path, idx_true_qg)
    compute_quantization_dists_by_bit(dataset_name, cluster_num, idx_true_qg_path, quantization_dists_qg_dir)
    t8= time.time()

    print('---------- Compute errors between true distances and per-bit quantized distances ----------')
    quantization_dists_qg_by_bit = load_quant_dists_qg(quantization_dists_qg_dir)
    clean_true_and_quant_across_bits(true_dists_qg, quantization_dists_qg_by_bit)
    dist_errors_by_bit = compute_dist_errors_by_bit(true_dists_qg, quantization_dists_qg_by_bit)
    t9 = time.time()

    print('---------- Compute probe-query data for each bit ----------')
    compute_probe_data_by_bit(dataset_name, cluster_num, probe_query_nprobes)
    t10 = time.time()

    to_f = float
    timing_dict = {
        "calculate_time4create_index": to_f(t2 - t1),
        "calculate_timefind_target_nprobe": to_f(t3 - t2),
        "calculate_time4query2centroid": to_f(t4 - t3),
        "calculate_time4p_probe": to_f(t5 - t4),
        "calculate_time4cluster_group": to_f(t6 - t5),
        "calculate_time4cluster_dist": to_f(t7 - t6),
        "calculate_time4quantization_dist_by_bit": to_f(t8 - t7),
        "calculate_time4dist_errors_by_bit": to_f(t9 - t8),
        "calculate_time4probe_by_bit": to_f(t10 - t9)
    }
    total_time = sum(timing_dict.values())
    timing_dict["total_time"] = total_time

    print(timing_dict)

    stats_dict = { "p_probe_csr": p_probe_csr}
    return cluster_counts, true_dists_qg, quantization_dists_qg_by_bit, stats_dict, dist_errors_by_bit, timing_dict

'''
'''
def save_cluster_counts(path: str, counts: np.ndarray) -> None:
    counts = np.asarray(counts, dtype=np.int32)
    np.save(path, counts)

def load_cluster_counts(path: str) -> np.ndarray:
    counts = np.load(path, allow_pickle=False)
    if counts.dtype != np.int32:
        counts = counts.astype(np.int32, copy=False)
    return counts

def pack_true_dists_qg(true_dists_qg: Dict[Tuple[int, int], np.ndarray],
                       dtype_vals=np.float32, dtype_idx=np.int32):
    for k in true_dists_qg.keys():
        if not (isinstance(k, tuple) and len(k) == 2):
            raise TypeError(f"expected keys like (q,g), got {type(k)}: {k}")

    pairs = sorted(true_dists_qg.keys())
    lengths = [int(np.asarray(true_dists_qg[p]).size) for p in pairs]
    total = int(np.sum(lengths, dtype=np.int32))

    vals = np.empty(total, dtype=dtype_vals)
    keys_q = np.empty(len(pairs), dtype=dtype_idx)
    keys_g = np.empty(len(pairs), dtype=dtype_idx)
    offsets = np.empty(len(pairs) + 1, dtype=np.int32); offsets[0] = 0

    pos = 0
    for i, (q, g) in enumerate(pairs):
        v = np.asarray(true_dists_qg[(q, g)], dtype=dtype_vals)
        n = int(v.size)
        vals[pos:pos+n] = v
        keys_q[i] = q
        keys_g[i] = g
        offsets[i+1] = offsets[i] + n
        pos += n
    return vals, keys_q, keys_g, offsets

def unpack_true_dists_qg(vals: np.ndarray, keys_q: np.ndarray,
                         keys_g: np.ndarray, offsets: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    out = {}
    for i in range(len(keys_q)):
        s, e = int(offsets[i]), int(offsets[i+1])
        out[(int(keys_q[i]), int(keys_g[i]))] = vals[s:e]
    return out

def save_true_dists_qg_npz(path: str, true_dists_qg: Dict[Tuple[int, int], np.ndarray]):
    vals, kq, kg, off = pack_true_dists_qg(true_dists_qg)
    np.savez_compressed(path, vals=vals, keys_q=kq, keys_g=kg, offsets=off, version=np.int32(1))

def load_true_dists_qg_npz(path: str) -> Dict[Tuple[int, int], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return unpack_true_dists_qg(z["vals"], z["keys_q"], z["keys_g"], z["offsets"])

def pack_idx_true_qg(idx_true_qg, dtype_vals=np.int32, dtype_idx=np.int32):
    for k in idx_true_qg.keys():
        if not (isinstance(k, tuple) and len(k) == 2):
            raise TypeError(f"expected keys like (q,g), got {type(k)}: {k}")

    pairs = sorted(idx_true_qg.keys())
    lengths = [int(np.asarray(idx_true_qg[p]).size) for p in pairs]
    total = int(np.sum(lengths, dtype=np.int64))

    vals    = np.empty(total, dtype=dtype_vals)
    keys_q  = np.empty(len(pairs), dtype=dtype_idx)
    keys_g  = np.empty(len(pairs), dtype=dtype_idx)
    offsets = np.empty(len(pairs) + 1, dtype=np.int32); offsets[0] = 0

    pos = 0
    for i, (q, g) in enumerate(pairs):
        v = np.asarray(idx_true_qg[(q, g)], dtype=dtype_vals)
        n = int(v.size)
        vals[pos:pos+n] = v
        keys_q[i] = q
        keys_g[i] = g
        offsets[i+1] = offsets[i] + n
        pos += n

    return vals, keys_q, keys_g, offsets

def unpack_idx_true_qg(vals, keys_q, keys_g, offsets):
    out = {}
    for i in range(len(keys_q)):
        s, e = int(offsets[i]), int(offsets[i+1])
        out[(int(keys_q[i]), int(keys_g[i]))] = vals[s:e]
    return out

def save_idx_true_qg_npz(path, idx_true_qg):
    vals, kq, kg, off = pack_idx_true_qg(idx_true_qg)
    np.savez(path, vals=vals, keys_q=kq, keys_g=kg, offsets=off, version=np.int32(1))

def load_idx_true_qg_npz(path):
    z = np.load(path, allow_pickle=False)
    return unpack_idx_true_qg(z["vals"], z["keys_q"], z["keys_g"], z["offsets"])


def save_stats_bundle_npz(path: str, bundle: Dict[str, Any]):
    out = {}
    p_probe: csr_matrix = bundle["p_probe_csr"]
    out["p_probe_data"] = p_probe.data
    out["p_probe_indices"] = p_probe.indices
    out["p_probe_indptr"] = p_probe.indptr
    out["p_probe_shape"] = np.asarray(p_probe.shape, dtype=np.int32)

    out["bundle_version"] = np.int32(1)

    np.savez_compressed(path, **out)

def load_stats_bundle_npz(path: str) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    bundle: Dict[str, Any] = {}

    shape = tuple(int(x) for x in z["p_probe_shape"])
    p_probe = csr_matrix((z["p_probe_data"], z["p_probe_indices"], z["p_probe_indptr"]), shape=shape)
    bundle["p_probe_csr"] = p_probe

    bundle["bundle_version"] = int(z["bundle_version"])
    return bundle

def load_quant_dists_qg(
    root: str
) -> Dict[int, Dict[Tuple[int, int], np.ndarray]]:
    rootp = Path(root)
    out: Dict[int, Dict[Tuple[int, int], np.ndarray]] = {}

    bit_dirs = sorted(
        [p for p in rootp.iterdir() if p.is_dir() and re.fullmatch(r"bit_\d+", p.name)],
        key=lambda p: int(p.name.split("_")[1])
    )

    for bdir in bit_dirs:
        bit = int(bdir.name.split("_")[1])

        vals   = np.memmap(bdir / "vals.f32",   dtype="<f4", mode="r")
        keys_q = np.memmap(bdir / "keys_q.i32", dtype="<i4", mode="r")
        keys_g = np.memmap(bdir / "keys_g.i32", dtype="<i4", mode="r")
        offs   = np.memmap(bdir / "offsets.i32",dtype="<i4", mode="r")

        n = len(keys_q)
        assert len(keys_g) == n and len(offs) == n + 1, "keys/offsets length mismatch"

        cur: Dict[Tuple[int, int], np.ndarray] = {}

        itemsize = np.dtype("<f4").itemsize  # 4
        for i in range(n):
            s = int(offs[i]); e = int(offs[i + 1])
            qi = int(keys_q[i]); g = int(keys_g[i])
            length = e - s
            arr = np.ndarray(
                shape=(length,),
                dtype=np.dtype("<f4"),
                buffer=vals,
                offset=s * itemsize,
                strides=(itemsize,)
            )
            arr.setflags(write=False)
            cur[(qi, g)] = arr

        out[bit] = cur

    return out

def save_quant_dists_qg(root: str, dists: Dict[int, Dict[Tuple[int,int], List[float]]]) -> None:
    rootp = Path(root)
    rootp.mkdir(parents=True, exist_ok=True)

    for bit in sorted(dists.keys()):
        m = dists[bit]
        keys = sorted(m.keys())

        keys_q  = np.empty(len(keys), dtype="<i4")
        keys_g  = np.empty(len(keys), dtype="<i4")
        offsets = np.empty(len(keys)+1, dtype="<i4")
        offsets[0] = 0

        total = 0
        for i, (qi, g) in enumerate(keys):
            keys_q[i] = int(qi)
            keys_g[i] = int(g)
            total += len(m[(qi, g)])
            offsets[i+1] = total

        vals = np.empty(total, dtype="<f4")
        cur = 0
        for (qi, g) in keys:
            arr = np.asarray(m[(qi, g)], dtype="<f4")
            n = arr.size
            vals[cur:cur+n] = arr
            cur += n

        bdir = rootp / f"bit_{bit:02d}"
        bdir.mkdir(parents=True, exist_ok=True)

        (bdir / "vals.f32").write_bytes(vals.tobytes())
        (bdir / "keys_q.i32").write_bytes(keys_q.tobytes())
        (bdir / "keys_g.i32").write_bytes(keys_g.tobytes())
        (bdir / "offsets.i32").write_bytes(offsets.tobytes())

        meta = {
            "bit": int(bit),
            "num_pairs": int(len(keys)),
            "num_vals": int(total),
            "dtype_vals": "f32",
            "dtype_keys": "i32",
            "dtype_offsets": "i32",
        }
        (bdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))


def _pack_error_dict(err_map: Dict[Key, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not err_map:
        return (
            np.asarray([], dtype=np.float32),
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=np.int32),
        )
    items = sorted(err_map.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    keys_q = np.fromiter((k[0] for k, _ in items), dtype=np.int32, count=len(items))
    keys_g = np.fromiter((k[1] for k, _ in items), dtype=np.int32, count=len(items))
    v_vals = np.fromiter((float(v) for _, v in items), dtype=np.float32, count=len(items))
    return v_vals, keys_q, keys_g


def _unpack_error_dict(v_vals: np.ndarray, keys_q: np.ndarray, keys_g: np.ndarray) -> Dict[Key, float]:
    if not (len(v_vals) == len(keys_q) == len(keys_g)):
        raise ValueError(
            f"unpack shape mismatch: len(v)={len(v_vals)}, len(kq)={len(keys_q)}, len(kg)={len(keys_g)}"
        )
    out: Dict[Key, float] = {}
    for qi, gi, v in zip(keys_q.astype(np.int32, copy=False),
                         keys_g.astype(np.int32, copy=False),
                         v_vals.astype(np.float32, copy=False)):
        out[(int(qi), int(gi))] = float(v)
    return out

def save_dist_errors_by_bit_npz(path: str, dist_errors_by_bit: Dict[int, Dict[Key, float]]) -> None:
    bits = sorted(dist_errors_by_bit.keys())
    to_save = {
        "bits": np.asarray(bits, dtype=np.int32),
        "version": np.int32(2),
    }

    for b in bits:
        v_vals, kq, kg = _pack_error_dict(dist_errors_by_bit.get(b, {}))
        prefix = f"b{b}_"
        to_save[prefix + "v"] = v_vals
        to_save[prefix + "keys_q"] = kq
        to_save[prefix + "keys_g"] = kg

    np.savez_compressed(path, **to_save)

def load_dist_errors_by_bit_npz(path: str) -> Dict[int, Dict[Key, float]]:
    z = np.load(path, allow_pickle=False)
    if "bits" not in z.files:
        raise KeyError(f"'bits' not found in {path}")

    bits = np.asarray(z["bits"], dtype=np.int32).tolist()
    version = int(np.asarray(z["version"], dtype=np.int32)) if "version" in z.files else 2
    if version != 2:
        raise ValueError(f"Unsupported dist_errors_by_bit npz version: {version}, expected 2.")

    out: Dict[int, Dict[Key, float]] = {}
    for b in bits:
        prefix = f"b{b}_"
        if not all((prefix + k) in z.files for k in ("v", "keys_q", "keys_g")):
            out[b] = {}
            continue

        v_vals = np.asarray(z[prefix + "v"], dtype=np.float32)
        kq     = np.asarray(z[prefix + "keys_q"], dtype=np.int32)
        kg     = np.asarray(z[prefix + "keys_g"], dtype=np.int32)
        out[b] = _unpack_error_dict(v_vals, kq, kg)

    return out

def save_timing_json(path: str, timing: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(timing, f, ensure_ascii=False, indent=2)

def load_timing_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        timing = json.load(f)
    return timing

def load_avg_dist_computation_time_by_bit_json(path: str) -> Dict[int, float]:
    result: Dict[int, float] = {}

    with open(path, "r") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            if "bit" not in obj:
                continue

            b = int(obj["bit"])
            if "avg_us_per_eval" in obj:
                avg_us = float(obj["avg_us_per_eval"])
            else:
                continue
            result[b] = avg_us
    return result

if __name__ == "__main__":
    dataset_name = 'msong'
    cluster_num = 4096

    root_dataset_dir = './data/{}'.format(dataset_name)

    base_path = os.path.join(root_dataset_dir, '{}_base.fvecs'.format(dataset_name))
    query_path = os.path.join(root_dataset_dir, '{}_query.fvecs'.format(dataset_name))
    centroids_path = os.path.join(root_dataset_dir, '{}_centroids_{}.fvecs'.format(dataset_name, cluster_num))
    clusterids_path = os.path.join(root_dataset_dir, '{}_clusterids_{}.ivecs'.format(dataset_name, cluster_num))

    cluster_counts_path = os.path.join(root_dataset_dir, '{}_cluster_counts.npy'.format(dataset_name))

    true_dists_qg_path = os.path.join(root_dataset_dir, '{}_true_dists_qg.npz'.format(dataset_name))
    idx_true_qg_path = os.path.join(root_dataset_dir, '{}_idx_true_qg.npz'.format(dataset_name))
    quantization_dists_qg_dir_path = os.path.join(root_dataset_dir, '{}_quantization_dists_qg'.format(dataset_name))
    dist_errors_by_bit_path = os.path.join(root_dataset_dir, '{}_dist_errors_by_bit.npz'.format(dataset_name))

    other_stats_path = os.path.join(root_dataset_dir, '{}_stats_bundle.npz'.format(dataset_name))

    cluster_DCC_by_bit_dir_path = os.path.join(root_dataset_dir, '{}_clusters_DCC_by_bit'.format(dataset_name))

    calculate_time_path = os.path.join(root_dataset_dir, '{}_calculate_time.json'.format(dataset_name))

    os.makedirs(quantization_dists_qg_dir_path, exist_ok=True)
    os.makedirs(cluster_DCC_by_bit_dir_path, exist_ok=True)

    metric = "euclidean"
    all_nprobes = [10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2200]
    # k = 100
    topK = 128
    q_batch = 1024

    base_vectors = read_fvecs(base_path, None)
    '''
        If the memory footprint of base_vectors exceeds the available GPU memory, set the 'prefer_gpu' parameter in 
        'compute_true_dists_with_ids_for_probed' to 'False' so that the computation is performed on the CPU. 
        If the memory footprint of base_vectors also exceeds the available machine memory, the data can be loaded 
        using the method described below, while reducing q_batch, for example to 256, to lower the peak memory usage.
    '''
    # base_vectors = memmap_fvecs(base_path)

    query_vectors = read_fvecs(query_path, None)
    centroids_vectors = read_fvecs(centroids_path, None)
    cluster_ids = read_ivecs(clusterids_path)
    cluster_ids = np.asarray(cluster_ids).reshape(-1)


    cluster_counts, true_dists_qg, quantization_dists_qg_by_bit, stats_dict, dist_errors_by_bit, timing_dict = build_all_stats(query_vectors, centroids_vectors, base_vectors, cluster_ids,
                                                             dataset_name, cluster_num, idx_true_qg_path, quantization_dists_qg_dir_path, topK, q_batch, metric)

    save_cluster_counts(cluster_counts_path, cluster_counts)
    save_true_dists_qg_npz(true_dists_qg_path, true_dists_qg)
    save_quant_dists_qg(quantization_dists_qg_dir_path, quantization_dists_qg_by_bit)
    save_stats_bundle_npz(other_stats_path, stats_dict)
    save_dist_errors_by_bit_npz(dist_errors_by_bit_path, dist_errors_by_bit)
    save_timing_json(calculate_time_path, timing_dict)


