import os
import subprocess
import struct
from typing import Any, Dict, Tuple, Iterable, Optional, List, Union, Literal
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.sparse import csr_matrix

try:
    import cupy as cp
    import cupyx.scipy.sparse as cpx_sp
    _HAS_CUPY = True
except Exception:
    cp = None
    cpx_sp = None
    _HAS_CUPY = False

import ruptures as rpt
import pulp
import time
from tqdm import tqdm
import json
import math
import warnings

from get_data_for_bit_allocation import load_cluster_counts, load_stats_bundle_npz, load_dist_errors_by_bit_npz, get_stats
from get_fitting_curve_formula import RecallCurveBank
from utils_python.data_rw import read_fvecs, read_ivecs, save_fvecs, save_ivecs

Array = Union[np.ndarray, "cp.ndarray"]
Key = Tuple[int, int]  # (qi, g)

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

def _median_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x)
    finite = np.isfinite(x)
    if not finite.any():
        return x
    med = np.median(x[finite])
    scale = med if abs(float(med)) > eps else 1.0
    return x / scale

def _nan_to_num_(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

def save_mat_txt(mat: np.ndarray, bits, path: str, sep: str = ","):
    mat = np.asarray(mat, dtype=np.float32)
    if not np.isfinite(mat).all():
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    header = "cluster\\t" + sep.join(f"b{b}" for b in bits) if sep != "," else "cluster," + ",".join(f"b{b}" for b in bits)
    idx = np.arange(mat.shape[0], dtype=np.int32).reshape(-1, 1)
    out = np.hstack([idx, mat])

    np.savetxt(path, out, delimiter=sep, fmt=["%d"] + ["%.6g"]*mat.shape[1], header=header, comments="")

def save_mat_bin(mat: np.ndarray, path: str, key: str = "D"):
    mat = np.asarray(mat, dtype=np.float32)

    if not np.isfinite(mat).all():
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    lower_path = path.lower()
    if lower_path.endswith(".npz"):
        np.savez_compressed(path, **{key: mat})
    elif lower_path.endswith(".npy"):
        np.save(path, mat)
    else:
        np.savez_compressed(path, **{key: mat})

def save_bits_as_bvecs(path: str, bits_per_cluster, cluster_num):
    b = np.asarray(bits_per_cluster, dtype=np.uint8).ravel()
    if b.size < cluster_num:
        raise ValueError(f"bits_per_cluster  length is insufficient: {b.size} < cluster_num={cluster_num}")
    if b.size > cluster_num:
        b = b[:cluster_num]

    with open(path, "wb") as f:
        for val in b:
            f.write(struct.pack("<i", 1))      # d = 1
            f.write(bytes([val]))


def write_best_b(file_path, target_recall, best_b, version):
    target_recall_str = str(target_recall)
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        if str(target_recall_str) not in config_data.keys():
            config_data[target_recall_str] = {version: best_b}
        else:
            config_data[target_recall_str][version] = best_b
    else:
        config_data = {target_recall_str: {version: best_b}}

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=4)

def write_best_alpha_B(file_path, target_recall, best_alpha_B, bit_allocation_target, version):
    target_recall_str = str(target_recall)
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        if target_recall_str not in config_data.keys():
            config_data[target_recall_str] = {bit_allocation_target: {version: best_alpha_B}}
        else:
            if bit_allocation_target not in config_data[target_recall_str].keys():
                config_data[target_recall_str][bit_allocation_target] = {version: best_alpha_B}
            else:
                config_data[target_recall_str][bit_allocation_target][version] = best_alpha_B
    else:
        config_data = {target_recall_str: {bit_allocation_target: {version: best_alpha_B}}}

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=4)

def write_best_alpha_T(file_path, target_recall, best_alpha_T, bit_allocation_target, version):
    target_recall_str = str(target_recall)
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        if target_recall_str not in config_data.keys():
            config_data[target_recall_str] = {bit_allocation_target: {version: best_alpha_T}}
        else:
            if bit_allocation_target not in config_data[target_recall_str].keys():
                config_data[target_recall_str][bit_allocation_target] = {version: best_alpha_T}
            else:
                config_data[target_recall_str][bit_allocation_target][version] = best_alpha_T
    else:
        config_data = {target_recall_str: {bit_allocation_target: {version: best_alpha_T}}}

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=4)

def write_best_group_k(file_path, target_recall, best_group_k, bit_allocation_target, version):
    target_recall_str = str(target_recall)
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        if target_recall_str not in config_data.keys():
            config_data[target_recall_str] = {bit_allocation_target: {version: best_group_k}}
        else:
            if bit_allocation_target not in config_data[target_recall_str].keys():
                config_data[target_recall_str][bit_allocation_target] = {version: best_group_k}
            else:
                config_data[target_recall_str][bit_allocation_target][version] = best_group_k
    else:
        config_data = {target_recall_str: {bit_allocation_target: {version: best_group_k}}}

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=4)

def get_best_b_from_recall(target_recall: float,
                            RCB,
                            bits: Iterable[int],
                            default_bit_if_all_fail: int = 9
                            ):
    bits_req = sorted(set(int(b) for b in bits))
    bits_avail = set(int(b) for b in RCB.available_bits())
    bits_used = [b for b in bits_req if b in bits_avail]
    if not bits_used:
        raise ValueError("bits has an empty intersection with RCB.available_bits(); cannot compute.")

    eligible = []
    for b in bits_used:
        pack = RCB._get_bit_pack(b)
        rg = pack["recall_grid"]
        if rg.size == 0:
            continue
        if float(rg.min()) <= target_recall <= float(rg.max()):
            eligible.append(b)

    if eligible:
        qps_vals = []
        for b in eligible:
            q = RCB.estimate_qps(b, np.array([target_recall], dtype=float))[0]
            qps_vals.append((b, float(q)))
        best_b = max(qps_vals, key=lambda kv: (kv[1], -kv[0]))[0]
    else:
        best_b = int(default_bit_if_all_fail)

    return best_b

def compute_constraints_from_recall(target_recall: float, N_b: int,
                                    RCB,
                                    bits: Iterable[int],
                                    default_bit_if_all_fail: int = 9,
                                    best_b = None
                                    ):
    bits_req = sorted(set(int(b) for b in bits))
    bits_avail = set(int(b) for b in RCB.available_bits())
    bits_used = [b for b in bits_req if b in bits_avail]
    if not bits_used:
        raise ValueError("bits has an empty intersection with RCB.available_bits(); cannot compute.")

    if best_b is None:
        best_b = get_best_b_from_recall(target_recall, RCB, bits, default_bit_if_all_fail)

    B = math.floor(best_b * N_b)
    Nc = None
    for b in bits_used:
        pack = RCB._get_bit_pack(b)
        if Nc is None:
            Nc = int(pack["Nc"])
        else:
            if int(pack["Nc"]) != Nc:
                raise ValueError(f"Nc is inconsistent across bits: bit={b} has Nc={pack['Nc']}, expected Nc={Nc}")

    dct_vec = np.zeros((len(bits_used),), dtype=float)         # (num_bits_used,)
    dcc_matrix = np.zeros((len(bits_used), Nc), dtype=float)   # (num_bits_used, Nc)

    for i, b in enumerate(bits_used):
        dct_vec[i] = RCB.estimate_dct(b, np.array([target_recall], dtype=float))[0]
        dcc_all = RCB.estimate_dcc_many(b, np.array([target_recall], dtype=float), range(Nc))
        dcc_matrix[i, :] = dcc_all[:, 0] if dcc_all.ndim == 2 else np.asarray(dcc_all).ravel()

    T_matrix = dct_vec[:, None] * dcc_matrix            # (num_bits_used, Nc)
    T_matrix = T_matrix / 1e6

    best_b_int = math.floor(best_b + 0.5)
    if best_b_int in bits_used:
        row = bits_used.index(best_b_int)
        T = float(T_matrix[row, :].sum())
    else:
        T = float("nan")

    best_b_nprobe = int(RCB.estimate_nprobe(best_b_int, np.array([target_recall], dtype=float))[0])

    return best_b, best_b_nprobe, B, T, T_matrix

def _build_D_tilde_backend(
    dist_errors_by_bit: Dict[int, Dict[Key, float]],
    p_probe_csr: csr_matrix,
    bits: Iterable[int],
    *,
    compute_dtype=np.float32,
    out_dtype=np.float32,
    backend: str = "gpu",   # "gpu" or "cpu"
):
    if backend not in ("gpu", "cpu"):
        raise ValueError(f"backend must be 'gpu' or 'cpu', got {backend}")

    bits = list(bits)
    Nq, Nc = p_probe_csr.shape

    if backend == "gpu":
        if not _HAS_CUPY:
            raise RuntimeError("backend='gpu' but CuPy is not available.")

        xp = cp
        sp_backend = cpx_sp

        # W_gpu: (Nq, Nc)
        W_mat = sp_backend.csr_matrix(p_probe_csr, dtype=compute_dtype)
        D_mat = xp.zeros((Nc, len(bits)), dtype=compute_dtype)

        for b_idx, b in enumerate(bits):
            vdict = dist_errors_by_bit.get(b, {})
            if not vdict:
                continue

            nnz_b = len(vdict)
            rows_host = np.empty(nnz_b, dtype=np.int32)
            cols_host = np.empty(nnz_b, dtype=np.int32)
            vals_host = np.empty(nnz_b, dtype=np.float32)

            i = 0
            for (qi, g), val in vdict.items():
                rows_host[i] = int(qi)
                cols_host[i] = int(g)
                vals_host[i] = np.float32(val)
                i += 1

            rows_dev = xp.asarray(rows_host, dtype=xp.int32)
            cols_dev = xp.asarray(cols_host, dtype=xp.int32)
            vals_dev = xp.asarray(vals_host, dtype=compute_dtype)

            Vb_mat = sp_backend.coo_matrix(
                (vals_dev, (rows_dev, cols_dev)),
                shape=(Nq, Nc)
            ).tocsr()

            WV_mat = W_mat.multiply(Vb_mat)
            numer_dev = xp.asarray(WV_mat.sum(axis=0)).ravel()

            D_mat[:, b_idx] = numer_dev

            del rows_host, cols_host, vals_host
            del rows_dev, cols_dev, vals_dev
            del Vb_mat, WV_mat, numer_dev

        D = xp.asnumpy(D_mat).astype(out_dtype, copy=False)
        return D.T  # (num_bits, Nc)

    else:
        xp = np
        sp_backend = sp

        W_mat = sp_backend.csr_matrix(p_probe_csr, dtype=compute_dtype)
        D_mat = xp.zeros((Nc, len(bits)), dtype=compute_dtype)

        for b_idx, b in enumerate(bits):
            vdict = dist_errors_by_bit.get(b, {})
            if not vdict:
                continue

            nnz_b = len(vdict)
            rows = np.empty(nnz_b, dtype=np.int32)
            cols = np.empty(nnz_b, dtype=np.int32)
            vals = np.empty(nnz_b, dtype=np.float32)

            i = 0
            for (qi, g), val in vdict.items():
                rows[i] = int(qi)
                cols[i] = int(g)
                vals[i] = np.float32(val)
                i += 1

            Vb_mat = sp_backend.coo_matrix(
                (vals.astype(compute_dtype, copy=False), (rows, cols)),
                shape=(Nq, Nc)
            ).tocsr()

            WV_mat = W_mat.multiply(Vb_mat)
            numer = np.asarray(WV_mat.sum(axis=0)).ravel()

            D_mat[:, b_idx] = numer

            del rows, cols, vals
            del Vb_mat, WV_mat, numer

        D = D_mat.astype(out_dtype, copy=False)
        return D.T  # (num_bits, Nc)


def build_D_tilde(
    dist_errors_by_bit: Dict[int, Dict[Key, float]],
    p_probe_csr: csr_matrix,        # (Nq, Nc), CPU scipy csr
    bits: Iterable[int],
    *,
    compute_dtype=np.float32,
    out_dtype=np.float32,
    prefer_gpu: bool = True,
    auto_fallback_to_cpu: bool = True,
):
    if prefer_gpu:
        try:
            return _build_D_tilde_backend(
                dist_errors_by_bit,
                p_probe_csr,
                bits,
                compute_dtype=compute_dtype,
                out_dtype=out_dtype,
                backend="gpu",
            )
        except Exception as e:
            if auto_fallback_to_cpu:
                warnings.warn(
                    f"[build_D_tilde] GPU execution failed, falling back to CPU. "
                    f"Original error: {repr(e)}"
                )
                if _is_gpu_oom_error(e):
                    _cleanup_gpu_memory()
            else:
                raise

    return _build_D_tilde_backend(
        dist_errors_by_bit,
        p_probe_csr,
        bits,
        compute_dtype=compute_dtype,
        out_dtype=out_dtype,
        backend="cpu",
    )

def segments_via_ruptures(
    sorted_vals: np.ndarray,
    k: int,
    *,
    min_size: int = 2,
    jump: int = 1,
    method: Literal["binseg", "dynp"] = "binseg",
) -> List[Tuple[int, int]]:
    x = np.asarray(sorted_vals, dtype=float).reshape(-1, 1)
    N = int(x.shape[0])

    if k <= 0:
        raise ValueError(f"k must be >= 1, got k={k}")
    if N == 0:
        return []
    if not np.isfinite(x).all():
        raise ValueError("sorted_vals contains NaN/Inf; clean it first.")
    if min_size <= 0:
        raise ValueError(f"min_size must be >= 1, got min_size={min_size}")

    if k > N:
        k = N

    k_max = max(1, N // min_size)
    if k > k_max:
        k = k_max

    if k == 1:
        return [(0, N - 1)]

    n_bkps_req = k - 1
    n_bkps_feasible = min(n_bkps_req, max(0, N // min_size - 1))
    if n_bkps_feasible <= 0:
        return [(0, N - 1)]

    try:
        if method == "dynp":
            algo = rpt.Dynp(model="l2", min_size=min_size).fit(x)
        else:
            algo = rpt.Binseg(model="l2", min_size=min_size, jump=jump).fit(x)

        bkps = algo.predict(n_bkps=n_bkps_feasible)
        cuts = [0] + bkps
        segs = [(cuts[i], cuts[i + 1] - 1) for i in range(len(cuts) - 1)]

        if len(segs) != n_bkps_feasible + 1:
            raise RuntimeError("ruptures returned an invalid number of segments")

        return segs
    except Exception:
        base = N // k
        rem = N % k
        cuts = [0]
        acc = 0
        for i in range(k):
            seg_len = base + (1 if i < rem else 0)
            acc += seg_len
            cuts.append(acc)
        segs = [(cuts[i], cuts[i + 1] - 1) for i in range(len(cuts) - 1)]

        out = []
        for l, r in segs:
            if not out:
                out.append([l, r])
            else:
                if (r - l + 1) < min_size:
                    out[-1][1] = r
                else:
                    out.append([l, r])
        return [(int(l), int(r)) for l, r in out]

def refine_segments_monotone(
    error_sorted: np.ndarray,
    segments: List[Tuple[int, int]],
    *,
    strict: bool = True,
    min_size: int = 2,
    on_infeasible: Literal["relax", "raise"] = "relax",
    max_pass: int = 10_000,
) -> List[Tuple[int, int]]:
    x = np.asarray(error_sorted, float)
    N = int(x.size)
    if N == 0 or len(segments) == 0:
        return segments[:]

    ps = np.zeros(N + 1, dtype=float)
    ps[1:] = np.cumsum(x)

    def seg_sum(l: int, r: int) -> float:
        return 0.0 if l > r else float(ps[r + 1] - ps[l])

    segs = [list(s) for s in segments]  # [[l,r], ...]

    def len_seg(i: int) -> int:
        l, r = segs[i]; return r - l + 1

    def can_borrow(i: int) -> bool:
        return len_seg(i) > min_size

    def move_one_left(i: int) -> bool:
        if i <= 0 or not can_borrow(i):
            return False
        l_prev, r_prev = segs[i - 1]
        l_cur,  r_cur  = segs[i]
        segs[i - 1][1] = r_prev + 1   # r_{i-1} += 1
        segs[i][0]     = l_cur + 1    # l_i     += 1
        return True

    def push_chain_left(j: int, stop_at: int) -> bool:
        if j <= stop_at:
            return False
        for i in range(j, stop_at, -1):
            ok = move_one_left(i)
            if not ok:
                return False
        return True

    def pair_ok(i_left: int, i_right: int, *, allow_equal: bool) -> bool:
        sl = seg_sum(*segs[i_left]); sr = seg_sum(*segs[i_right])
        return (sl > sr) if not allow_equal else (sl >= sr)

    allow_equal_now = False if strict else True
    changed = True
    passes = 0

    while changed and passes < max_pass:
        changed = False
        passes += 1

        for t in range(len(segs) - 1, 0, -1):
            if pair_ok(t - 1, t, allow_equal=allow_equal_now):
                continue

            fixed_this_pair = False
            while not pair_ok(t - 1, t, allow_equal=allow_equal_now):
                if move_one_left(t):
                    changed = True
                    fixed_this_pair = True
                    continue

                j = None
                for z in range(t + 1, len(segs)):
                    if can_borrow(z):
                        j = z
                        break

                if j is None:
                    break

                if push_chain_left(j, t):
                    changed = True
                    fixed_this_pair = True
                    continue
                else:
                    break

            if strict and (not fixed_this_pair) and (not pair_ok(t - 1, t, allow_equal=False)):
                pass

        if not changed:
            all_ok = True
            for t in range(len(segs) - 1, 0, -1):
                if not pair_ok(t - 1, t, allow_equal=allow_equal_now):
                    all_ok = False
                    break
            if all_ok:
                break
            else:
                if strict:
                    if not allow_equal_now:
                        allow_equal_now = True
                        changed = True
                    else:
                        if on_infeasible == "relax":
                            break
                        else:  # "raise"
                            raise RuntimeError("Could not produce strictly decreasing segments for the given k/min_size, even after relaxing to non-increasing segments.")

    return [(int(l), int(r)) for (l, r) in segs]

def group_by_sorted_error_and_sum(
    D: np.ndarray,
    T_matrix: np.ndarray,
    bits,
    best_b: int,
    k: int,
    cluster_counts: np.ndarray,
    *,
    min_size: int = 2,
    jump: int = 1,
):
    if D.ndim != 2 or T_matrix.ndim != 2:
        raise ValueError("D / T_matrix must be two-dimensional matrices")
    if D.shape != T_matrix.shape:
        raise ValueError(f"D and T_matrix shapes do not match: {D.shape} vs {T_matrix.shape}")

    bits = list(bits)
    num_bits, Nc = D.shape

    cluster_counts = np.asarray(cluster_counts)
    if cluster_counts.shape[0] != Nc:
        raise ValueError(f"cluster_counts length mismatch: {cluster_counts.shape[0]} vs Nc={Nc}")

    best_b_int = math.floor(best_b + 0.5)
    if best_b_int not in bits:
        raise ValueError(f"best_b={best_b_int} is not in bits={bits}")

    if not (1 <= k <= Nc):
        raise ValueError(f"k={k}  is out of range; expected [1..Nc={Nc}]")

    row_idx = bits.index(best_b_int)
    d_best = D[row_idx, :]

    order = np.argsort(-d_best, kind="mergesort")
    error_sorted = d_best[order]
    cluster_ids_sorted = np.arange(Nc, dtype=int)[order]
    cluster_id_to_rank = {str(int(cid)): int(rank) for rank, cid in enumerate(cluster_ids_sorted)}

    segments = segments_via_ruptures(
        error_sorted, k, min_size=min_size, jump=jump, method="binseg"
    )

    segments = refine_segments_monotone(error_sorted, segments, strict=True, min_size=min_size)

    if len(segments) != len(set(segments)):
        raise RuntimeError("Duplicate segments found; internal logic error")
    if len(segments) != len(segments_via_ruptures(error_sorted, len(segments), min_size=1)):
        pass

    D_sorted_cols = D[:, order]
    T_sorted_cols = T_matrix[:, order]
    counts_sorted = cluster_counts[order]

    k_eff = len(segments)
    D_group_sum = np.zeros((num_bits, k_eff), dtype=D.dtype)
    T_group_sum = np.zeros((num_bits, k_eff), dtype=T_matrix.dtype)
    group_counts = np.zeros((k_eff,), dtype=counts_sorted.dtype)

    for j, (l, r) in enumerate(segments):
        seg_len = (r - l + 1)
        D_sum = D_sorted_cols[:, l:r + 1].sum(axis=1)
        D_group_sum[:, j] = D_sum

        T_group_sum[:, j] = T_sorted_cols[:, l:r + 1].sum(axis=1)
        group_counts[j] = counts_sorted[l:r + 1].sum()

    return (
        cluster_id_to_rank,
        error_sorted,
        cluster_ids_sorted,
        D_sorted_cols,
        T_sorted_cols,
        D_group_sum,
        T_group_sum,
        segments,
        group_counts,
    )

def reorder_centroids_and_remap_assignments(
    centroids_vectors,
    cluster_ids,
    cluster_ids_sorted,
    cluster_id_to_rank,
) -> Tuple[np.ndarray, np.ndarray]:
    centroids_vectors = np.asarray(centroids_vectors)
    Nc, dim = centroids_vectors.shape

    cluster_ids_sorted = np.asarray(cluster_ids_sorted, dtype=int)
    if cluster_ids_sorted.ndim != 1 or cluster_ids_sorted.size != Nc:
        raise ValueError("cluster_ids_sorted must be shape (Nc,) and cover all clusters exactly once.")

    centroids_sorted = centroids_vectors[cluster_ids_sorted, :]   # (Nc, dim)

    map_arr = np.full((Nc,), -1, dtype=int)

    for k, v in cluster_id_to_rank.items():
        kk = int(k)
        vv = int(v)
        map_arr[kk] = vv

    cluster_ids_arr = np.asarray(cluster_ids).astype(int, copy=False)
    orig_shape = cluster_ids_arr.shape
    flat = cluster_ids_arr.reshape(-1)

    ranked_flat = map_arr[flat]

    cluster_ids_ranked = ranked_flat.reshape(orig_shape)

    return centroids_sorted, cluster_ids_ranked

def expand_group_bits_to_sorted_clusters(
    segments: List[Tuple[int,int]],
    bits_per_group: np.ndarray,      # (k,)
    Nc: int
) -> np.ndarray:
    k = len(segments)
    bits_per_group = np.asarray(bits_per_group).reshape(-1)
    if bits_per_group.size != k:
        raise ValueError(f"bits_per_group  length ({bits_per_group.size}) must equal the number of segments ({k})")
    out = np.zeros((Nc,), dtype=int)
    for j, (l, r) in enumerate(segments):
        if not (0 <= l <= r < Nc):
            raise ValueError(f"segment {(l,r)} out of range for Nc={Nc}")
        out[l:r+1] = int(bits_per_group[j])
    return out

def solve_group_bit_allocation_MILP(
    D_tilde_group: np.ndarray,
    T_matrix_group: np.ndarray,
    bits: Union[List[int], np.ndarray],
    group_counts: np.ndarray,
    B_total: float,
    T_total: float,
    alpha_B: float = 1.0,
    alpha_T: float = 1.0,
    lambda_penalty: Optional[float] = None,
    time_limit_s: Optional[int] = None,
    msg: bool = False,
) -> Dict[str, object]:
    D = np.asarray(D_tilde_group, dtype=np.float32)
    T = np.asarray(T_matrix_group, dtype=np.float32)
    if D.shape != T.shape or D.ndim != 2:
        raise ValueError(f"D_tilde_group and T_matrix_group must be two-dimensional with the same shape, got {D.shape} vs {T.shape}")
    num_bits, k = D.shape

    bits_arr = np.asarray(bits, dtype=np.float32).reshape(-1)
    if bits_arr.size != num_bits:
        raise ValueError(f"bits length ({bits_arr.size}) must equal the number of D/T rows num_bits={num_bits}")

    group_counts = np.asarray(group_counts, dtype=np.float64).reshape(-1)
    if group_counts.size != k:
        raise ValueError(f"group_counts length ({group_counts.size}) must equal the number of groups k={k}")

    model = pulp.LpProblem("GroupAdaptiveBits", pulp.LpMinimize)

    X = [[pulp.LpVariable(f"x_{g}_{bi}", lowBound=0, upBound=1, cat="Binary")
          for bi in range(num_bits)] for g in range(k)]

    coeff = D.T.reshape(-1).tolist()
    vars_flat = [X[g][bi] for g in range(k) for bi in range(num_bits)]
    model += pulp.lpDot(coeff, vars_flat)

    if lambda_penalty is not None and float(lambda_penalty) != 0.0:
        lam = float(lambda_penalty)
        pen_coeff = []
        for g in range(k):
            for bi in range(num_bits):
                pen_coeff.append(lam * float(group_counts[g] * bits_arr[bi]))
        model += pulp.lpDot(pen_coeff, vars_flat)

    for g in range(k):
        model += pulp.lpSum(X[g][bi] for bi in range(num_bits)) == 1, f"onehot_g{g}"

    # sum_g sum_b (group_counts[g] * bits[b]) * x[g,b] <= alpha_B * B_total
    bit_coeff = []
    for g in range(k):
        for bi in range(num_bits):
            bit_coeff.append(float(group_counts[g] * bits_arr[bi]))
    model += pulp.lpDot(bit_coeff, vars_flat) <= float(alpha_B * B_total), "budget_bits"

    # sum_g sum_b T[b,g] * x[g,b] <= alpha_T * T_total
    time_coeff = T.T.reshape(-1).astype(float).tolist()   # (k*num_bits,)
    model += pulp.lpDot(time_coeff, vars_flat) <= float(alpha_T * T_total), "budget_time"

    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit_s) if time_limit_s else pulp.PULP_CBC_CMD(msg=msg)
    status = model.solve(solver)
    status_str = pulp.LpStatus[status]

    if status_str in ("Infeasible", "Unbounded"):
        raise RuntimeError(f"MILP {status_str}: check whether the B_total / alpha_T*T_total constraints are too tight")
    elif status_str != "Optimal":
        print(f"[WARN] MILP status={status_str},returning the current best feasible solution, which may be suboptimal")

    x_val = np.array([[pulp.value(X[g][bi]) for bi in range(num_bits)] for g in range(k)], dtype=float)
    chosen_bi = x_val.argmax(axis=1).astype(int)          # (k,)
    bits_per_group = bits_arr[chosen_bi].astype(int)      # (k,)


    bit_total = float((group_counts * bits_per_group).sum())
    time_total = float(T[chosen_bi, np.arange(k)].sum())

    return {
        "status": status_str,
        "bits_per_group": bits_per_group,     # (k,)
        "bit_total": bit_total,
        "time_total": time_total
    }

def bit_allocation_verify(base_path, query_path, groundtruth_path, new_centroids_path, new_clusterids_path, index_path,
                          bits_per_cluster4run_path, verify_query_record_path, class_record, target_recall, init_nprobe):
    try:
        verify_db_cmd1 = ["./bin/ivf_rabitq_indexing_dynamic_bit",
                          base_path, new_centroids_path, new_clusterids_path,
                          bits_per_cluster4run_path, index_path]

        verify_db_cmd2 = ["./bin/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe",
                          index_path, query_path, groundtruth_path, verify_query_record_path,
                          class_record, f"{target_recall}", "3", str(init_nprobe)]

        subprocess.run(verify_db_cmd1, check=True)
        subprocess.run(verify_db_cmd2, check=True)
    except Exception as e:
        pass

def get_best_QPS(verify_query_record_path, class_record, target_recall):
    df = pd.read_csv(verify_query_record_path)

    df_cls = df[
        (df["class"] == class_record) &
        (df["target_recall"] == target_recall)
        ]

    if df_cls.empty:
        print(f"No record found with class == {class_record} and target_recall == {target_recall} record")
        return None

    df_ok = df_cls[df_cls["real_recall"] >= target_recall]

    if df_ok.empty:
        print(f"class == {class_record}, target_recall == {target_recall} has no record with real_recall >= target_recall")
        return None

    idx = df_ok["QPS"].idxmax()
    best_qps = df_ok.loc[idx, "QPS"]

    return best_qps


if __name__ == "__main__":
    dataset_name = 'msong'
    cluster_num = 4096

    root_dataset_dir = './data/{}'.format(dataset_name)

    base_path = os.path.join(root_dataset_dir, '{}_base.fvecs'.format(dataset_name))
    query_path = os.path.join(root_dataset_dir, '{}_query.fvecs'.format(dataset_name))
    groundtruth_path = os.path.join(root_dataset_dir, '{}_groundtruth.ivecs'.format(dataset_name))
    centroids_path = os.path.join(root_dataset_dir, '{}_centroids_{}.fvecs'.format(dataset_name, cluster_num))
    clusterids_path = os.path.join(root_dataset_dir, '{}_clusterids_{}.ivecs'.format(dataset_name, cluster_num))

    cluster_counts_path = os.path.join(root_dataset_dir, '{}_cluster_counts.npy'.format(dataset_name))
    other_stats_path = os.path.join(root_dataset_dir, '{}_stats_bundle.npz'.format(dataset_name))
    dist_errors_by_bit_path = os.path.join(root_dataset_dir, '{}_dist_errors_by_bit.npz'.format(dataset_name))
    probe_query_record_path = os.path.join(root_dataset_dir, 'probe_query_record.csv')
    cluster_DCC_by_bit_dir_path = os.path.join(root_dataset_dir, '{}_clusters_DCC_by_bit'.format(dataset_name))

    curve_formula_dir_path = os.path.join(root_dataset_dir, '{}_curve_formula_by_bit'.format(dataset_name))

    risk_mat_path = os.path.join(root_dataset_dir, '{}_{}_risk_mat.npz'.format(dataset_name, cluster_num))

    best_b_path = os.path.join(root_dataset_dir, '{}_{}_best_b.json'.format(dataset_name, cluster_num))
    best_alpha_B_path = os.path.join(root_dataset_dir, '{}_{}_best_alpha_B.json'.format(dataset_name, cluster_num))
    best_group_k_path = os.path.join(root_dataset_dir, '{}_{}_best_group_k.json'.format(dataset_name, cluster_num))

    verify_query_record_path = os.path.join(root_dataset_dir, "verify_query_record_main_experiment.csv")

    allocated_total_bits_record_path = os.path.join(root_dataset_dir, "allocated_total_bits_main_experiment.json")

    initial_bit_allocation_time_path = os.path.join(root_dataset_dir, 'initial_bit_allocation_time_main_experiment.json')

    best_b_nprobe_path = os.path.join(root_dataset_dir, 'best_b_nprobe_main_experiment.json')

    if os.path.exists(allocated_total_bits_record_path):
        with open(allocated_total_bits_record_path, "r", encoding="utf-8") as f:
            records = json.load(f)
            bits_total_dict = {(r["target_recall"], r["best_b"], r["alpha_B"], r["group_k"]): r["bit_total"]
                                for r in records}
    else:
        bits_total_dict = {}

    if os.path.exists(initial_bit_allocation_time_path):
        with open(initial_bit_allocation_time_path, "r", encoding="utf-8") as f:
            bit_allocation_time_data = json.load(f)
    else:
        bit_allocation_time_data = {}

    if os.path.exists(best_b_nprobe_path):
        with open(best_b_nprobe_path, "r", encoding="utf-8") as f:
            best_b_nprobe_dict = json.load(f)
    else:
        best_b_nprobe_dict = {}

    bits = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    alpha_B_lis = [0.99]
    alpha_T = 1.0
    lambda_penalty = 0.0

    group_k_lis = [16,64]

    target_recall_lis = [0.9]

    # A small number of 'best_b' values that are not multiples of 0.5 are included to further evaluate the
    # maximum compression ratio achievable by AdaBitQ on the given dataset at the target recall.
    if dataset_name == 'msong':
        best_b_dic = {0.9:[2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95:[3.1, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99:[5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9]}
    if dataset_name == 'tiny':
        best_b_dic = {0.9: [3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7.2, 7.5, 8, 8.5, 9]}
    if dataset_name == 'gist':
        best_b_dic = {0.9: [2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7, 7.5, 8, 8.5, 9]}
    if dataset_name == 'openai':
        best_b_dic = {0.9:[2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95:[3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99:[6, 6.5, 7, 7.5, 8, 8.5, 9]}
    if dataset_name == 'deep':
        best_b_dic = {0.9:[3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95:[4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99:[7, 7.5, 8, 8.5, 9]}
    if dataset_name == 'yandex_deep':
        best_b_dic = {0.9: [4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7.7, 8, 8.5, 9]}

    cluster_counts = load_cluster_counts(cluster_counts_path)
    stats_dict = load_stats_bundle_npz(other_stats_path)
    dist_errors_by_bit = load_dist_errors_by_bit_npz(dist_errors_by_bit_path)

    N_b = cluster_counts.sum()
    p_probe_csr = stats_dict["p_probe_csr"]

    print('----------------Compute the bit-cluster relative distance-error matrix----------------')
    t1 = time.time()
    D_tilde = build_D_tilde(dist_errors_by_bit, p_probe_csr, bits)
    t2 = time.time()
    save_mat_bin(D_tilde, risk_mat_path, key='D')

    for target_recall in tqdm(target_recall_lis, total = len(target_recall_lis)):
        best_b_lis  = best_b_dic[target_recall]
        bit_allocation_time_data[target_recall] = {}

        print('----------------Compute best bit, best nprobe, total bit budget, total distance-computation time budget, and bit-cluster time matrix----------------')
        RCB = RecallCurveBank(curve_formula_dir_path)
        for best_b in tqdm(best_b_lis, total=len(best_b_lis)):
            t3 = time.time()
            time_data = {}

            risk_mat_sorted_txt_path = os.path.join(root_dataset_dir,
                                '{}_{}_{}_{}_risk_mat_sorted.txt'.format(dataset_name, cluster_num, target_recall, best_b))
            risk_mat_sorted_path = os.path.join(root_dataset_dir,
                                '{}_{}_{}_{}_risk_mat_sorted.npz'.format(dataset_name, cluster_num, target_recall, best_b))
            time_mat_path = os.path.join(root_dataset_dir,
                                '{}_{}_{}_{}_time_mat.npz'.format(dataset_name, cluster_num, target_recall, best_b))
            time_mat_sorted_path = os.path.join(root_dataset_dir,
                                '{}_{}_{}_{}_time_mat_sorted.npz'.format(dataset_name, cluster_num, target_recall, best_b))

            best_b, best_b_nprobe, B, T, T_matrix = compute_constraints_from_recall(target_recall, N_b, RCB, bits, best_b = best_b)

            target_recall_key = str(target_recall)
            best_b_key = str(best_b)
            if target_recall_key not in best_b_nprobe_dict:
                best_b_nprobe_dict[target_recall_key] = {}
            best_b_nprobe_dict[target_recall_key][best_b_key] = best_b_nprobe
            t4 = time.time()
            save_mat_bin(T_matrix, time_mat_path, key='T')

            print(f'chosen_bit: {best_b}, chosen_nprobe: {best_b_nprobe}, B_budget: {B}')

            for alpha_B in tqdm(alpha_B_lis, total = len(alpha_B_lis)):
                for group_k in tqdm(group_k_lis, total = len(group_k_lis)):
                    print(f'---------------- target_recall: {target_recall}, best_b: {best_b}, alpha_B: {alpha_B}, group_k: {group_k}----------------')
                    print('----------------Group clusters with 1D k-means, then compute bit-group relative distance-error and time matrices---------')
                    cluster_id_to_rank, _, cluster_ids_sorted, D_tilde_sorted, T_matrix_sorted, D_tilde_group, T_matrix_group, seg_ments, group_counts = group_by_sorted_error_and_sum(
                                                                                                                            D_tilde, T_matrix, bits, best_b, group_k, cluster_counts)

                    save_mat_txt(D_tilde_sorted.T, bits, risk_mat_sorted_txt_path, sep=",")
                    save_mat_bin(D_tilde_sorted, risk_mat_sorted_path, key='D')
                    save_mat_bin(T_matrix_sorted, time_mat_sorted_path, key='T')

                    new_centroids_path = os.path.join(root_dataset_dir, '{}_centroids_{}_{}_{}_{}_{}_{}.fvecs'.format
                    (dataset_name, cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))
                    new_clusterids_path = os.path.join(root_dataset_dir, '{}_clusterids_{}_{}_{}_{}_{}_{}.ivecs'.format
                    (dataset_name, cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))

                    print('----------------Solve group bit allocation----------------')
                    res = None
                    for alpha_T_try in (1.0, 1.11):
                        try:
                            res = solve_group_bit_allocation_MILP(
                                D_tilde_group=D_tilde_group,
                                T_matrix_group=T_matrix_group,
                                bits=bits,
                                group_counts=group_counts,
                                B_total=B,
                                T_total=T,
                                alpha_B=alpha_B,
                                alpha_T=alpha_T_try,
                                lambda_penalty=lambda_penalty,
                                time_limit_s=None,
                                msg=False
                            )
                            print(f'used alpha_T: {alpha_T_try}')
                            break
                        except Exception:
                            res = None

                    if res is None:
                        print("Current allocation constraints are too tight; skipping")
                        continue

                    bits_per_group = res["bits_per_group"]  # (k,)
                    bits_per_cluster = expand_group_bits_to_sorted_clusters(
                        segments=seg_ments, bits_per_group=bits_per_group, Nc=cluster_num)

                    print("----------------Reorder centroids and cluster IDs using cluster_id_to_rank and cluster_ids_sorted--------")
                    centroids_vectors = read_fvecs(centroids_path, None)
                    cluster_ids = read_ivecs(clusterids_path)
                    centroids_vectors_sorted, cluster_ids_ranked = reorder_centroids_and_remap_assignments(
                        centroids_vectors, cluster_ids, cluster_ids_sorted, cluster_id_to_rank)
                    save_fvecs(centroids_vectors_sorted, new_centroids_path)
                    save_ivecs(cluster_ids_ranked, new_clusterids_path)

                    bit_total = res["bit_total"]
                    time_total = res["time_total"]
                    print(f"Total bit budget: {B}, current total bits: {bit_total}")
                    print(f"Total distance-computation time budget: {T}, current total distance-computation time: {time_total}")

                    bits_total_dict[(target_recall, best_b, alpha_B, group_k)] = int(bit_total)

                    bits_per_cluster4check_path = os.path.join(root_dataset_dir, "{}_bits_per_cluster_{}_{}_{}_{}_{}_{}.txt".format(
                            dataset_name, cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))
                    bits_per_cluster4run_path = os.path.join(root_dataset_dir, "{}_bits_per_cluster_{}_{}_{}_{}_{}_{}.bvecs".format(
                            dataset_name, cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))

                    save_bits_as_bvecs(bits_per_cluster4run_path, bits_per_cluster, cluster_num)
                    np.savetxt(
                        bits_per_cluster4check_path,
                        np.c_[np.arange(len(bits_per_cluster)), bits_per_cluster],
                        fmt="%d",
                        delimiter="\t",
                        header="cluster\tbit",
                        comments=""
                    )
            t5 = time.time()

            #'''
            print('---------------- Start validation ----------------')
            best_QPS = 0
            best_group_k = None
            best_total_bits = None

            for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
                print(f'---------------- 当前 alpha_B: {alpha_B} ----------------')
                current_best_QPS = -1
                current_best_group_k = None
                current_best_bit_total = None

                # 在当前 alpha_B 下遍历所有 group_k
                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    # 如果该组合在前面的 MILP 求解阶段被跳过，则这里也跳过
                    if (target_recall, best_b, alpha_B, group_k) not in bits_total_dict:
                        print(f"跳过 best_b={best_b}, alpha_B={alpha_B}, group_k={group_k}，因为前面没有成功生成 bit allocation")
                        continue

                    new_centroids_path = os.path.join(root_dataset_dir, '{}_centroids_{}_{}_{}_{}_{}_{}.fvecs'.format
                    (dataset_name, cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))
                    new_clusterids_path = os.path.join(root_dataset_dir, '{}_clusterids_{}_{}_{}_{}_{}_{}.ivecs'.format
                    (dataset_name, cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))

                    bits_per_cluster4run_path = os.path.join(root_dataset_dir,
                                                             "{}_bits_per_cluster_{}_{}_{}_{}_{}_{}.bvecs".format(
                                                                 dataset_name, cluster_num, target_recall, best_b,
                                                                 group_k, alpha_B, alpha_T))

                    index_path = os.path.join(
                        root_dataset_dir, "ivf_{}_dynamic_bit_{}_{}_{}_{}_{}.index".format(
                            cluster_num, target_recall, best_b, group_k, alpha_B, alpha_T))
                    class_record = "dynamic_bit_{}_{}_{}_{}_{}".format(target_recall, best_b, group_k, alpha_B, alpha_T)

                    bit_allocation_verify(
                        base_path, query_path, groundtruth_path,
                        new_centroids_path, new_clusterids_path,
                        index_path, bits_per_cluster4run_path,
                        verify_query_record_path, class_record, target_recall, str(best_b_nprobe)
                    )
                    os.remove(index_path)

                    QPS = get_best_QPS(verify_query_record_path, class_record, target_recall)
                    if QPS is None:
                        QPS = 0

                    bit_total = bits_total_dict[(target_recall, best_b, alpha_B, group_k)]

                    print(f"best_b={best_b}, alpha_B={alpha_B}, group_k={group_k}, QPS={QPS}, bit_total={bit_total}")

                    if QPS > current_best_QPS:
                        current_best_QPS = QPS
                        current_best_group_k = group_k
                        current_best_bit_total = bit_total

                best_alpha_B_CR = alpha_B
                best_group_k_CR = current_best_group_k
                best_QPS = current_best_QPS
                best_total_bits = current_best_bit_total
            #'''
            t6 = time.time()

            time_data['build_D_tilde_time'] = t2 - t1
            time_data['compute_constraints_time'] = t4 - t3
            time_data['bit_allocation_time'] = t5 - t4
            time_data['verify_time'] = t6 - t5
            total_time = sum(time_data.values())
            time_data['total_bit_allocation_time'] = total_time

            bit_allocation_time_data[target_recall][best_b] = time_data

    with open(initial_bit_allocation_time_path, "w", encoding="utf-8") as f:
        json.dump(bit_allocation_time_data, f, ensure_ascii=False, indent=4)

    records = [
        {
            "target_recall": float(target_recall),
            "best_b": float(best_b),
            "alpha_B": float(alpha_B),
            "group_k": int(group_k),
            "bit_total": int(bit_total),
        }
        for (target_recall, best_b, alpha_B, group_k), bit_total in bits_total_dict.items()
    ]

    with open(allocated_total_bits_record_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=4)

    with open(best_b_nprobe_path, "w", encoding="utf-8") as f:
        json.dump(best_b_nprobe_dict, f, ensure_ascii=False, indent=4)


