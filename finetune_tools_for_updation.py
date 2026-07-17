import os
import numpy as np
import pandas as pd
import shutil

def _clean_nonneg_1d(x):
    """Sanitize values and return a 1D non-negative vector."""
    x = np.asarray(x, dtype=np.float32)
    x = np.where(np.isfinite(x), x, 0.0)
    x = np.clip(x, 0.0, None)
    return x.reshape(-1)

def _normalize(x, eps=1e-12):
    """Normalize a non-negative vector into a probability distribution."""
    x = np.asarray(x, dtype=np.float32)
    n = int(x.size)
    if n == 0:
        return x
    s = float(np.sum(x))
    if s <= eps:
        return np.full((n,), 1.0 / n, dtype=np.float32)
    return x / (s + eps)

def _js_divergence(p, q, eps=1e-12, normalize_to_01=False):
    """Jensen-Shannon divergence; optionally normalize by ln(2) to map into [0, 1]."""
    p = _normalize(_clean_nonneg_1d(p), eps)
    q = _normalize(_clean_nonneg_1d(q), eps)

    if p.size != q.size:
        raise ValueError(f"JS divergence expects same length, got p:{p.shape} q:{q.shape}")

    m = 0.5 * (p + q)

    def _kl(a, b):
        a = np.clip(a, eps, None)
        b = np.clip(b, eps, None)
        return float(np.sum(a * (np.log(a) - np.log(b))))

    js = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return js / np.log(2.0) if normalize_to_01 else js

def gate_update(
    D_vec_at_b, last_D_vec_at_b,
    *,
    theta_JS=0.04,
    js_normalized=True,
    eps=1e-12
):
    D_cur  = _clean_nonneg_1d(D_vec_at_b)
    D_prev = _clean_nonneg_1d(last_D_vec_at_b)

    if D_cur.size != D_prev.size:
        raise ValueError(f"D size mismatch: cur={D_cur.shape}, prev={D_prev.shape}")

    JS_E = _js_divergence(D_cur, D_prev, eps=eps, normalize_to_01=js_normalized)
    need_update = (JS_E > theta_JS)

    info = {
        "JS_E": float(JS_E),
        "theta_JS": float(theta_JS),
        "js_normalized": bool(js_normalized),
        "D_shape_cur": tuple(D_cur.shape),
        "D_shape_prev": tuple(D_prev.shape)
    }
    return need_update, info

def get_best_QPS_at_target_recall(probe_data_path, b, target_recall):
    df = pd.read_csv(probe_data_path)

    mask_bit = (df["bit"] == b)
    df_bit = df[mask_bit]

    mask_recall = (df_bit["recall"] >= target_recall)
    df_filtered = df_bit[mask_recall]

    if df_filtered.empty:
        idx = df_bit["recall"].idxmax()
        best_row = df_bit.loc[idx]
    else:
        idx = df_filtered["QPS"].idxmax()
        best_row = df_filtered.loc[idx]

    best_qps = best_row["QPS"]
    return best_qps


def pick_anchor_bits(
    b_star,
    offsets,
    valid_bits = (2,3,4,5,6,8,9),
):
    valid_set = set(valid_bits)

    def push(cand, off_sign):
        """Clamp candidates and skip bit 7 by moving once in the offset direction."""
        if cand == 7:
            step = 1 if off_sign >= 0 else -1
            cand += step

        if cand < 2:
            cand = 2
        elif cand > 9:
            cand = 9
        if cand in valid_set:
            chosen.add(cand)

    chosen = set()
    for off in offsets:
        c = b_star + off
        push(c, 0 if off == 0 else (1 if off > 0 else -1))

    if b_star == 7 and 7 in chosen:
        chosen.remove(7)

    return sorted(list(chosen))

def pick_anchor_bits_new(
    b_star,
    offsets,
    valid_bits = (2,3,4,5,6,7,8,9),
):
    valid_set = set(valid_bits)

    def push(cand):
        if cand < 2:
            cand = 2
        elif cand > 9:
            cand = 9
        if cand in valid_set:
            chosen.add(cand)

    chosen = set()
    for off in offsets:
        c = b_star + off
        push(c)

    return sorted(list(chosen))

def _weighted_median(x, w):
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float(np.median(x[np.isfinite(x)]) if np.any(np.isfinite(x)) else 1.0)
    x, w = x[m], w[m]
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    cw = np.cumsum(w)
    cutoff = 0.5 * cw[-1]
    return float(x[np.searchsorted(cw, cutoff)])

def _fit_loglin_over_bits(anchor_bits, ratios, eps=1e-12, k_clip=1.0):
    """Fit log(ratio)=a+k*b over anchor bits and clip k to limit extrapolation."""
    b = np.asarray(anchor_bits, dtype=np.float32)
    r = np.asarray(ratios, dtype=np.float32)
    r = np.clip(r, eps, None)
    y = np.log(r)
    A = np.stack([np.ones_like(b), b], axis=1)  # (m,2)
    a, k = np.linalg.lstsq(A, y, rcond=None)[0]
    k = float(np.clip(k, -k_clip, k_clip))
    a = float(a)
    return lambda bb: float(np.exp(a + k * float(bb)))

def _fit_lin_over_bits(anchor_bits, y, k_clip=1.0):
    """
    Linear fit: y = a + k*b, without log transform.
    anchor_bits: (A,)
    y: (A,)
    return: f(bb) -> float
    """
    b = np.asarray(anchor_bits, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    A = np.stack([np.ones_like(b), b], axis=1)  # (A,2)
    a, k = np.linalg.lstsq(A, y, rcond=None)[0]
    k = float(np.clip(k, -k_clip, k_clip))
    a = float(a)
    return lambda bb: float(a + k * float(bb))

def calibrate_D_matrix_old(
    D_old, bits_all, anchor_bits, D_new_on_anchors,
    *,
    cluster_weights=None,        # shape (Nc,), preferably window cluster access frequency or DCC sum
    min_w=1e-6,                  # active cluster threshold
    clip_ratio=(1e-3, 1e3),
    k_clip_global=0.8,
    k_clip_cluster=1.2,
    shrink_tau=50.0,             # shrinkage strength; larger is more conservative
    enforce_monotone=True,
):
    # Legacy multiplicative calibration. It can keep zero old errors at zero.
    bits_all = list(bits_all)
    anchor_bits = list(anchor_bits)
    Nb, Nc = D_old.shape
    assert Nb == len(bits_all)
    assert D_new_on_anchors.shape == (len(anchor_bits), Nc)

    # Use anchor error means as fallback weights when explicit access weights are unavailable.
    if cluster_weights is None:
        w = np.mean(D_new_on_anchors, axis=0)
    else:
        w = np.asarray(cluster_weights, dtype=np.float32)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 0.0)

    # Treat clusters with non-zero anchor values as active.
    eps0 = 1e-12
    active_mask = (np.max(D_new_on_anchors, axis=0) > eps0)  # (Nc,)
    inactive_mask = ~active_mask

    anchor_rows = [bits_all.index(b) for b in anchor_bits]

    # Estimate the global scale s_D(b) from active clusters.
    sd_pts = []
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]
        denom = np.maximum(D_old[j, :], 1e-12)
        ratio = D_new_on_anchors[i, :] / denom
        ratio = np.clip(ratio, clip_ratio[0], clip_ratio[1])

        active = active_mask & (w > min_w)
        if np.any(active):
            sd = _weighted_median(ratio[active], w[active])
        else:
            # Fall back to an unweighted active median, then to 1.0.
            if np.any(active_mask):
                sd = float(np.median(ratio[active_mask]))
            else:
                sd = 1.0

        sd_pts.append(sd)

    sd_fn = _fit_loglin_over_bits(anchor_bits, np.array(sd_pts), k_clip=k_clip_global)

    D_prime = np.empty_like(D_old, dtype=np.float32)
    for j, b in enumerate(bits_all):
        D_prime[j, :] = sd_fn(b) * D_old[j, :]

    # Fit cluster-level residuals r_g(b).
    residual_pts = []
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]
        res = D_new_on_anchors[i, :] / np.maximum(D_prime[j, :], 1e-12)
        res = np.clip(res, clip_ratio[0], clip_ratio[1])
        residual_pts.append(res)
    residual_pts = np.stack(residual_pts, axis=0)  # (3, Nc)

    D_new = np.empty_like(D_old, dtype=np.float32)

    # Access weights can be used for shrinkage in [0, 1].
    # Small weights push r(b) toward 1; large weights keep the fitted value.
    # beta = w / (w + shrink_tau + 1e-12)

    for g in range(Nc):
        ratios_g = residual_pts[:, g]
        r_fn = _fit_loglin_over_bits(anchor_bits, ratios_g, k_clip=k_clip_cluster)

        for j, b in enumerate(bits_all):
            r_hat = r_fn(b)
            # Shrink toward 1: r = exp(beta*log(r_hat)) = r_hat^beta
            #r = float(np.exp(beta[g] * np.log(np.clip(r_hat, clip_ratio[0], clip_ratio[1]))))
            r = float(np.clip(r_hat, clip_ratio[0], clip_ratio[1]))
            D_new[j, g] = r * D_prime[j, g]

    # Freeze anchors by writing back observed values.
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]
        D_new[j, :] = D_new_on_anchors[i, :]

    # Optional monotonicity: higher bit should not increase error.
    if enforce_monotone:
        for g in range(Nc):
            best = D_new[0, g]
            for j in range(1, Nb):
                best = min(best, D_new[j, g])
                D_new[j, g] = best
        # Re-freeze anchors after monotonic projection.
        for i, b in enumerate(anchor_bits):
            j = anchor_rows[i]
            D_new[j, :] = D_new_on_anchors[i, :]

    # Enforce zero values for inactive clusters.
    D_new[:, inactive_mask] = 0.0

    # Re-freeze anchors after inactive-cluster handling.
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]
        D_new[j, :] = D_new_on_anchors[i, :]

    return D_new

def calibrate_D_matrix_add(
    D_old, bits_all, anchor_bits, D_new_on_anchors,
    *,
    cluster_weights=None,        # shape (Nc,)
    min_w=1e-6,
    k_clip_global=0.8,           # slope clip for global delta, in error/bit
    k_clip_cluster=1.2,          # slope clip for cluster residual, in error/bit
    enforce_monotone=False,
    eps0=1e-12,
):
    bits_all = list(bits_all)
    anchor_bits = list(anchor_bits)
    Nb, Nc = D_old.shape
    assert Nb == len(bits_all)
    assert D_new_on_anchors.shape == (len(anchor_bits), Nc)

    # Weights are only used for weighted medians of anchor deltas.
    if cluster_weights is None:
        w = np.mean(D_new_on_anchors, axis=0)
    else:
        w = np.asarray(cluster_weights, dtype=np.float32)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 0.0)

    active_mask = (np.max(D_new_on_anchors, axis=0) > eps0)  # (Nc,)
    inactive_mask = ~active_mask

    anchor_rows = [bits_all.index(b) for b in anchor_bits]

    # =========================================================
    # 1) Global additive offset dg(b): weighted median(new - old) over active clusters.
    # =========================================================
    dg_pts = []
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]

        delta_vec = D_new_on_anchors[i, :] - D_old[j, :]  # (Nc,)

        # Estimate the global offset on active clusters only.
        active = active_mask & (w > min_w)
        if np.any(active):
            dg = _weighted_median(delta_vec[active], w[active])
        else:
            if np.any(active_mask):
                dg = float(np.median(delta_vec[active_mask]))
            else:
                dg = 0.0
        dg_pts.append(dg)

    dg_fn = _fit_lin_over_bits(anchor_bits, np.array(dg_pts, dtype=np.float32), k_clip=k_clip_global)

    # Baseline: D_base = D_old + dg(b).
    D_base = np.empty_like(D_old, dtype=np.float32)
    for j, b in enumerate(bits_all):
        D_base[j, :] = D_old[j, :] + float(dg_fn(b))

    # Keep values non-negative after the global offset.
    D_base = np.where(np.isfinite(D_base), D_base, 0.0).astype(np.float32)
    D_base = np.maximum(D_base, 0.0)

    # =========================================================
    # 2) Cluster additive residual dr_g(b): fit (new - base) on top of D_base.
    # =========================================================
    D_new = D_base.copy()

    for g in range(Nc):
        # Residual observations for this cluster at anchor bits.
        res_pts = []
        for i, b in enumerate(anchor_bits):
            j = anchor_rows[i]
            res_pts.append(float(D_new_on_anchors[i, g] - D_base[j, g]))
        res_pts = np.asarray(res_pts, dtype=np.float32)

        # Fit the residual as a linear function of bit.
        res_fn = _fit_lin_over_bits(anchor_bits, res_pts, k_clip=k_clip_cluster)

        for j, b in enumerate(bits_all):
            D_new[j, g] = D_base[j, g] + float(res_fn(b))

    # Non-negative constraint.
    D_new = np.where(np.isfinite(D_new), D_new, 0.0).astype(np.float32)
    D_new = np.maximum(D_new, 0.0)

    # Freeze anchors by writing back observed values.
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]
        D_new[j, :] = D_new_on_anchors[i, :]

    # Optional monotonicity: higher bit should not increase error.
    if enforce_monotone:
        for g in range(Nc):
            best = D_new[0, g]
            for j in range(1, Nb):
                best = min(best, D_new[j, g])
                D_new[j, g] = best
        # Re-freeze anchors.
        for i, b in enumerate(anchor_bits):
            j = anchor_rows[i]
            D_new[j, :] = D_new_on_anchors[i, :]

    # Force inactive clusters to zero across all bits.
    D_new[:, inactive_mask] = 0.0

    # Final anchor freeze.
    for i, b in enumerate(anchor_bits):
        j = anchor_rows[i]
        D_new[j, :] = D_new_on_anchors[i, :]

    return D_new

def calibrate_D_matrix(
    D_old, bits_all, anchor_bits, D_new_on_anchors,
    *,
    cluster_weights=None,
    min_w=1e-6,
    k_clip_global=0.8,
    k_clip_cluster=1.2,
    enforce_monotone=False,
    eps0=1e-12,
    eps_mode="quantile",
    eps_fixed=1e-9,
    eps_q=0.01,
    eps_min=1e-12,
    eps_max=1e-3,
):
    bits_all = list(bits_all)
    anchor_bits = list(anchor_bits)
    Nb, Nc = D_old.shape
    assert Nb == len(bits_all)
    assert D_new_on_anchors.shape == (len(anchor_bits), Nc)

    # ---------- weights ----------
    if cluster_weights is None:
        w = np.mean(D_new_on_anchors, axis=0)
    else:
        w = np.asarray(cluster_weights, dtype=np.float32)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 0.0)

    # ---------- active/inactive ----------
    active_mask = (np.max(D_new_on_anchors, axis=0) > eps0)
    inactive_mask = ~active_mask

    anchor_rows = np.array([bits_all.index(b) for b in anchor_bits], dtype=np.int64)

    # ---------- choose eps ----------
    if eps_mode == "fixed":
        eps = float(eps_fixed)
    elif eps_mode == "quantile":
        vals = D_new_on_anchors[:, active_mask].ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            vals = D_old.ravel()
            vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            eps = float(eps_min)
        else:
            eps = float(np.quantile(np.maximum(vals, 0.0), eps_q))
    else:
        raise ValueError("eps_mode must be 'quantile' or 'fixed'")
    eps = float(np.clip(eps, eps_min, eps_max))

    # ---------- precompute log(old+eps), log(new_anchor+eps) ----------
    D_old_pos = np.maximum(D_old.astype(np.float32), 0.0)
    L_old = np.log(D_old_pos + np.float32(eps)).astype(np.float32)          # (Nb,Nc)

    D_new_pos = np.maximum(D_new_on_anchors.astype(np.float32), 0.0)
    L_new_anc = np.log(D_new_pos + np.float32(eps)).astype(np.float32)      # (A,Nc)

    L_old_anc = L_old[anchor_rows, :]                                       # (A,Nc)
    delta_log_anc = (L_new_anc - L_old_anc).astype(np.float32)              # (A,Nc)

    # =========================================================
    # 1) Global dg(b): compute one weighted median per anchor.
    # =========================================================
    # active clusters for dg estimation
    active_for_dg = active_mask & (w > min_w)
    dg_pts = np.empty(len(anchor_bits), dtype=np.float32)

    for i in range(len(anchor_bits)):
        v = delta_log_anc[i, :]
        if np.any(active_for_dg):
            dg_pts[i] = float(_weighted_median(v[active_for_dg], w[active_for_dg]))
        else:
            dg_pts[i] = float(np.median(v[active_mask])) if np.any(active_mask) else 0.0

    # Fit scalar dg(b) = a + k*b once, instead of calling a lambda for each row.
    b = np.asarray(anchor_bits, dtype=np.float32)
    A = np.stack([np.ones_like(b), b], axis=1)          # (A,2)
    a_dg, k_dg = np.linalg.lstsq(A, dg_pts, rcond=None)[0]
    k_dg = float(np.clip(k_dg, -k_clip_global, k_clip_global))
    a_dg = float(a_dg)

    bits_vec = np.asarray(bits_all, dtype=np.float32)   # (Nb,)
    dg_all = (a_dg + k_dg * bits_vec).astype(np.float32) # (Nb,)

    # Base: L_old + dg(b)
    D_base_log = L_old + dg_all[:, None]                # (Nb,Nc)

    # =========================================================
    # 2) Cluster residual dr_g(b): vectorized fit for all clusters.
    #    dr_anchor = L_new_anc - D_base_log(anchor_rows,:)
    # =========================================================
    dr_anc = (L_new_anc - D_base_log[anchor_rows, :]).astype(np.float32)   # (A,Nc)

    # Vectorized linear fit: solve a_g and k_g for every cluster.
    b64 = np.asarray(anchor_bits, dtype=np.float64)
    bc = b64 - b64.mean()
    denom = float(np.sum(bc * bc) + 1e-12)

    # (Nc,)
    k = (bc[:, None] * dr_anc.astype(np.float64)).sum(axis=0) / denom
    k = np.clip(k, -k_clip_cluster, k_clip_cluster).astype(np.float32)
    a = (dr_anc.mean(axis=0).astype(np.float32) - k * np.float32(b64.mean()))  # (Nc,)

    # Evaluate residuals for all bits: (Nb, Nc).
    dr_all = a[None, :] + bits_vec[:, None] * k[None, :]

    D_new_log = D_base_log + dr_all

    # ---------- back to value space ----------
    D_new = (np.exp(D_new_log.astype(np.float32)) - np.float32(eps)).astype(np.float32)
    D_new = np.where(np.isfinite(D_new), D_new, 0.0).astype(np.float32)
    D_new = np.maximum(D_new, 0.0)

    # ---------- freeze anchors ----------
    D_new[anchor_rows, :] = D_new_on_anchors.astype(np.float32)

    # ---------- monotone (optional) ----------
    # Use minimum.accumulate instead of a nested loop.
    if enforce_monotone:
        # Requires bits_all and D_old rows to be sorted by increasing bit.
        D_new = np.minimum.accumulate(D_new, axis=0)
        D_new[anchor_rows, :] = D_new_on_anchors.astype(np.float32)

    # ---------- inactive clusters forced 0 ----------
    D_new[:, inactive_mask] = 0.0
    D_new[anchor_rows, :] = D_new_on_anchors.astype(np.float32)

    return D_new

def _pava_increasing(y, w=None):
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if w is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(w, dtype=np.float64)

    # blocks: each block has (start, end, value, weight_sum)
    starts = list(range(n))
    ends   = list(range(n))
    vals   = y.copy().tolist()
    wsums  = w.copy().tolist()

    i = 0
    while i < len(vals) - 1:
        if vals[i] <= vals[i + 1] + 1e-15:
            i += 1
            continue
        # merge i and i+1
        totw = wsums[i] + wsums[i + 1]
        avg  = (vals[i] * wsums[i] + vals[i + 1] * wsums[i + 1]) / totw
        vals[i]  = avg
        wsums[i] = totw
        ends[i]  = ends[i + 1]
        # delete block i+1
        del vals[i + 1], wsums[i + 1], starts[i + 1], ends[i + 1]
        if i > 0:
            i -= 1

    out = np.empty(n, dtype=np.float64)
    for s, e, v in zip(starts, ends, vals):
        out[s:e + 1] = v
    return out.astype(np.float32)

def _pava_decreasing(y, w=None):
    return -_pava_increasing(-np.asarray(y, dtype=np.float32), w=w)

def _make_interp_fn(nprobe, val, kind="log"):
    """
    Interpolate along the nprobe axis.
    - kind="log": linear interpolation on log(val), suitable for positive QPS/DCT.
    - kind="logit": linear interpolation on logit(recall), suitable for recall in [0, 1].
    """
    nprobe = np.asarray(nprobe, dtype=np.float32)
    val = np.asarray(val, dtype=np.float32)

    order = np.argsort(nprobe)
    x = nprobe[order]
    y = val[order]

    if kind == "log":
        y = np.log(np.clip(y, 1e-12, None))
        def f(xq):
            xq = np.asarray(xq, dtype=np.float32)
            yq = np.interp(xq, x, y, left=y[0], right=y[-1])
            return np.exp(yq)
        return f

    if kind == "logit":
        y = np.clip(y, 1e-6, 1 - 1e-6)
        y = np.log(y / (1 - y))
        def f(xq):
            xq = np.asarray(xq, dtype=np.float32)
            yq = np.interp(xq, x, y, left=y[0], right=y[-1])
            p = 1 / (1 + np.exp(-yq))
            return np.clip(p, 0.0, 1.0)
        return f

    raise ValueError("unknown kind")

def _load_probe_csv_to_map(csv_path):
    df = pd.read_csv(csv_path)
    out = {}
    for b, gdf in df.groupby('bit'):
        out[int(b)] = gdf.sort_values('nprobe').reset_index(drop=True).copy()
    return out

# ---------- numeric transforms ----------
def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))

def _safe_log(x, eps=1e-12):
    return np.log(np.clip(x, eps, None))

def _safe_exp(x, cap=50.0):
    return np.exp(np.clip(x, -cap, cap))

# ---------- vectorized linear fit: y ~= a + k*b ----------
def _fit_line_over_bits(anchor_bits, Y, k_clip=0.8):
    """
    anchor_bits: (A,)
    Y: (A, M), one fit per nprobe; returns a, k: (M,)
    """
    b = np.asarray(anchor_bits, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    bc = b - b.mean()
    denom = np.sum(bc * bc) + 1e-12
    k = (bc[:, None] * Y).sum(axis=0) / denom
    k = np.clip(k, -k_clip, k_clip)
    a = Y.mean(axis=0) - k * b.mean()
    return a, k

def _eval_line(a, k, bits_all):
    """
    a,k: (M,)
    bits_all: (Nb,)
    -> (Nb, M)
    """
    bits_all = np.asarray(bits_all, dtype=np.float64)
    return a[None, :] + bits_all[:, None] * k[None, :]

# ---------- 1D interpolation: old -> axis_nprobes ----------
def _interp_1d(x_old, y_old, x_new, kind="log"):
    x_old = np.asarray(x_old, dtype=np.float64)
    y_old = np.asarray(y_old, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)

    order = np.argsort(x_old)
    x = x_old[order]
    y = y_old[order]

    if kind == "log":
        y = _safe_log(y)
        yq = np.interp(x_new, x, y, left=y[0], right=y[-1])
        return _safe_exp(yq)
    elif kind == "logit":
        y = _logit(y)
        yq = np.interp(x_new, x, y, left=y[0], right=y[-1])
        return np.clip(_sigmoid(yq), 0.0, 1.0)
    else:
        yq = np.interp(x_new, x, y, left=y[0], right=y[-1])
        return yq

# ---------- within-bit monotonic projection: O(M) ----------
def _enforce_within_bit_monotone(recall, qps, dct):
    recall = np.clip(recall, 0.0, 1.0)
    dct = np.clip(dct, 1e-12, None)
    qps = np.clip(qps, 1e-12, None)

    recall = np.maximum.accumulate(recall)              # increasing
    dct    = np.maximum.accumulate(dct)                 # increasing
    qps    = np.minimum.accumulate(qps)                 # decreasing
    return recall, qps, dct

def adjust_probe_data(
    old_csv_path: str,
    new_anchor_csv_path: str,
    bits_all: list[int],
    anchor_bits: list[int],
    out_csv_path: str,
    *,
    ref_axis_bit: int,

    clip_ratio=(1e-3, 1e3),

    enforce_within_bit_monotone: bool = True,
    enforce_recall_bit_monotone: bool = True,
    enforce_dct_bit_monotone: bool = True,

    outside_decay_pow: float = 1.5,
    delta_clip_abs: float = 0.20,
    anchor_weight: float = 1e9,

    # log(x + eps) settings for QPS/DCT.
    qps_eps_mode: str = "quantile",   # "fixed" | "quantile"
    dct_eps_mode: str = "quantile",   # "fixed" | "quantile"
    qps_eps_fixed: float = 1e-3,
    dct_eps_fixed: float = 1e-3,
    eps_q: float = 0.01,
    eps_min: float = 1e-6,
    eps_max: float = 1e6,
):
    """
    Propagate recall as an additive delta.
    Propagate QPS/DCT in log space and restore with exp(log(old + eps) + delta) - eps.

    The implementation caches DataFrames by bit, vectorizes bit-axis interpolation,
    and keeps anchor freezing, monotonicity constraints, and output format unchanged.
    """
    bits_all = sorted(list(bits_all))
    anchor_bits = sorted(list(anchor_bits))
    anchor_set = set(anchor_bits)

    old_df = pd.read_csv(old_csv_path)
    new_df = pd.read_csv(new_anchor_csv_path)

    # -------------------------
    # Cache groups by bit to avoid repeated DataFrame filtering.
    # -------------------------
    old_by_bit = {
        int(b): g.sort_values("nprobe").reset_index(drop=True)
        for b, g in old_df.groupby("bit", sort=False)
    }

    new_by_bit = {
        int(b): g.sort_values("nprobe").reset_index(drop=True)
        for b, g in new_df.groupby("bit", sort=False)
    }

    # -------------------------
    # 0) axis nprobes
    # -------------------------
    new_ref = new_by_bit.get(int(ref_axis_bit), None)

    if new_ref is None or new_ref.empty:
        ref_axis_bit = anchor_bits[len(anchor_bits) // 2]
        new_ref = new_by_bit.get(int(ref_axis_bit), None)

        if new_ref is None or new_ref.empty:
            raise ValueError(f"ref_axis_bit={ref_axis_bit} not found in new_anchor_csv_path")

    axis_nprobes = new_ref["nprobe"].to_numpy(dtype=int)
    M = len(axis_nprobes)

    # -------------------------
    # 1) anchors frozen output
    # -------------------------
    anchor_out = {}

    for b in anchor_bits:
        dfb = new_by_bit.get(int(b), None)

        if dfb is None or dfb.empty:
            raise ValueError(f"anchor bit {b} missing in new_anchor_csv_path")

        dfb = dfb.copy()
        dfb["recall"] = np.clip(dfb["recall"].astype(float), 0.0, 1.0)
        dfb["QPS"] = np.clip(dfb["QPS"].astype(float), 0.0, None)
        dfb["DCT"] = np.clip(dfb["DCT"].astype(float), 0.0, None)

        anchor_out[b] = dfb

    # -------------------------
    # 2) Align old data for all bits to the common axis.
    # -------------------------
    old_map = {}

    for b in bits_all:
        dfb = old_by_bit.get(int(b), None)

        if dfb is None or dfb.empty:
            raise ValueError(f"bit {b} missing in old_csv_path")

        n_old = dfb["nprobe"].to_numpy(dtype=int)
        rec_old = dfb["recall"].to_numpy(float)
        qps_old = dfb["QPS"].to_numpy(float)
        dct_old = dfb["DCT"].to_numpy(float)

        rec_a = _interp_1d(n_old, rec_old, axis_nprobes, kind="logit")
        qps_a = _interp_1d(n_old, np.clip(qps_old, 0.0, None), axis_nprobes, kind="log")
        dct_a = _interp_1d(n_old, np.clip(dct_old, 0.0, None), axis_nprobes, kind="log")

        rec_a = np.clip(rec_a, 0.0, 1.0)
        qps_a = np.clip(qps_a, 0.0, None)
        dct_a = np.clip(dct_a, 0.0, None)

        if enforce_within_bit_monotone:
            rec_a, qps_a, dct_a = _enforce_within_bit_monotone(rec_a, qps_a, dct_a)

        old_map[b] = (rec_a, qps_a, dct_a)

    # -------------------------
    # 3) Align new anchors to the common axis for delta computation.
    # -------------------------
    new_anchor_axis = {}

    for b in anchor_bits:
        dfb = anchor_out[b]

        n_new = dfb["nprobe"].to_numpy(dtype=int)
        rec_new = dfb["recall"].to_numpy(float)
        qps_new = dfb["QPS"].to_numpy(float)
        dct_new = dfb["DCT"].to_numpy(float)

        rec_a = _interp_1d(n_new, rec_new, axis_nprobes, kind="logit")
        qps_a = _interp_1d(n_new, np.clip(qps_new, 0.0, None), axis_nprobes, kind="log")
        dct_a = _interp_1d(n_new, np.clip(dct_new, 0.0, None), axis_nprobes, kind="log")

        new_anchor_axis[b] = (
            np.clip(rec_a, 0.0, 1.0),
            np.clip(qps_a, 0.0, None),
            np.clip(dct_a, 0.0, None),
        )

    # -------------------------
    # Choose eps adaptively from anchor data.
    # -------------------------
    def _choose_eps(vals_2d_list, mode, fixed):
        if mode == "fixed":
            return float(np.clip(fixed, eps_min, eps_max))

        if mode != "quantile":
            raise ValueError("eps_mode must be 'fixed' or 'quantile'")

        vv = []

        for X in vals_2d_list:
            x = np.asarray(X, dtype=np.float64).ravel()
            x = x[np.isfinite(x)]

            if x.size:
                vv.append(x)

        if not vv:
            return float(np.clip(fixed, eps_min, eps_max))

        x = np.concatenate(vv, axis=0)
        x = np.clip(x, 0.0, None)

        e = float(np.quantile(x, eps_q))
        return float(np.clip(e, eps_min, eps_max))

    qps_eps = _choose_eps(
        [new_anchor_axis[b][1] for b in anchor_bits],
        qps_eps_mode,
        qps_eps_fixed,
    )

    dct_eps = _choose_eps(
        [new_anchor_axis[b][2] for b in anchor_bits],
        dct_eps_mode,
        dct_eps_fixed,
    )

    def _logp_qps(x):
        return np.log(np.clip(np.asarray(x, dtype=np.float64), 0.0, None) + qps_eps)

    def _logp_dct(x):
        return np.log(np.clip(np.asarray(x, dtype=np.float64), 0.0, None) + dct_eps)

    def _expm_qps(y):
        return np.exp(np.clip(np.asarray(y, dtype=np.float64), -50.0, 50.0)) - qps_eps

    def _expm_dct(y):
        return np.exp(np.clip(np.asarray(y, dtype=np.float64), -50.0, 50.0)) - dct_eps

    dlo = float(np.log(clip_ratio[0]))
    dhi = float(np.log(clip_ratio[1]))

    # -------------------------
    # 4) Compute deltas on anchor bits.
    # -------------------------
    A = len(anchor_bits)
    anchor_b = np.asarray(anchor_bits, dtype=np.float64)

    drec_anc = np.zeros((A, M), dtype=np.float64)
    dlog_qps_anc = np.zeros((A, M), dtype=np.float64)
    dlog_dct_anc = np.zeros((A, M), dtype=np.float64)

    for i, b in enumerate(anchor_bits):
        old_rec, old_qps, old_dct = old_map[b]
        new_rec, new_qps, new_dct = new_anchor_axis[b]

        drec_anc[i] = np.clip(new_rec - old_rec, -delta_clip_abs, delta_clip_abs)

        dlog_qps_anc[i] = np.clip(
            _logp_qps(new_qps) - _logp_qps(old_qps),
            dlo,
            dhi,
        )

        dlog_dct_anc[i] = np.clip(
            _logp_dct(new_dct) - _logp_dct(old_dct),
            dlo,
            dhi,
        )

    # -------------------------
    # 5) Propagate deltas to all bits.
    # -------------------------
    min_b, max_b = bits_all[0], bits_all[-1]
    min_a, max_a = anchor_bits[0], anchor_bits[-1]

    bits_all_arr = np.asarray(bits_all, dtype=np.float64)
    Nb = len(bits_all)

    def _interp_over_bits(Yanc):
        """
        Yanc: (A, M)
        return: (Nb, M)
        """
        Yanc = np.asarray(Yanc, dtype=np.float64)

        idx_r = np.searchsorted(anchor_b, bits_all_arr, side="left")
        idx_r = np.clip(idx_r, 0, len(anchor_b) - 1)
        idx_l = np.clip(idx_r - 1, 0, len(anchor_b) - 1)

        x_l = anchor_b[idx_l]
        x_r = anchor_b[idx_r]

        denom = x_r - x_l
        denom = np.where(denom == 0, 1.0, denom)

        t = (bits_all_arr - x_l) / denom

        out = (1.0 - t[:, None]) * Yanc[idx_l, :] + t[:, None] * Yanc[idx_r, :]

        left_mask = bits_all_arr <= anchor_b[0]
        right_mask = bits_all_arr >= anchor_b[-1]

        if np.any(left_mask):
            out[left_mask, :] = Yanc[0, :]

        if np.any(right_mask):
            out[right_mask, :] = Yanc[-1, :]

        return out

    dlog_qps_all = _interp_over_bits(dlog_qps_anc)
    dlog_dct_all = _interp_over_bits(dlog_dct_anc)

    drec_interp = _interp_over_bits(drec_anc)
    drec_all = drec_interp.copy()

    def _beta_left(b):
        denom = max(min_a - min_b, 1e-12)
        beta = (b - min_b) / denom
        return float(np.clip(beta, 0.0, 1.0)) ** float(outside_decay_pow)

    def _beta_right(b):
        denom = max(max_b - max_a, 1e-12)
        beta = (max_b - b) / denom
        return float(np.clip(beta, 0.0, 1.0)) ** float(outside_decay_pow)

    for bi, b in enumerate(bits_all):
        if b < min_a:
            drec_all[bi, :] = _beta_left(b) * drec_anc[0, :]
        elif b > max_a:
            drec_all[bi, :] = _beta_right(b) * drec_anc[-1, :]

    # -------------------------
    # 6) Generate non-anchor output rows.
    # -------------------------
    out_rows = [anchor_out[b].copy() for b in anchor_bits]

    bit_to_i = {b: i for i, b in enumerate(bits_all)}
    non_anchor_bits = sorted([b for b in bits_all if b not in anchor_set])

    for b in non_anchor_bits:
        i = bit_to_i[b]
        rec_old, qps_old, dct_old = old_map[b]

        qps_new = _expm_qps(_logp_qps(qps_old) + dlog_qps_all[i])
        dct_new = _expm_dct(_logp_dct(dct_old) + dlog_dct_all[i])

        qps_new = np.clip(qps_new, 1e-12, None)
        dct_new = np.clip(dct_new, 1e-12, None)

        rec_new = np.clip(rec_old + drec_all[i], 0.0, 1.0)

        if enforce_within_bit_monotone:
            rec_new, qps_new, dct_new = _enforce_within_bit_monotone(
                rec_new,
                qps_new,
                dct_new,
            )

        out_rows.append(pd.DataFrame({
            "bit": b,
            "nprobe": axis_nprobes.astype(int),
            "recall": rec_new.astype(float),
            "QPS": qps_new.astype(float),
            "DCT": dct_new.astype(float),
        }))

    df_out = pd.concat(out_rows, ignore_index=True)

    # -------------------------
    # 7) Enforce cross-bit monotonicity at each fixed nprobe.
    # -------------------------
    if (enforce_recall_bit_monotone or enforce_dct_bit_monotone) and non_anchor_bits:
        df_non = df_out[df_out["bit"].isin(non_anchor_bits)].copy()
        df_non = df_non.sort_values(["bit", "nprobe"]).reset_index(drop=True)

        Nb_non = len(non_anchor_bits)

        rec_mat = df_non["recall"].to_numpy(dtype=np.float64).reshape(Nb_non, M)
        dct_mat = df_non["DCT"].to_numpy(dtype=np.float64).reshape(Nb_non, M)
        qps_mat = df_non["QPS"].to_numpy(dtype=np.float64).reshape(Nb_non, M)

        P = len(bits_all)
        pos = {b: k for k, b in enumerate(bits_all)}

        anc_rec_axis = np.stack(
            [new_anchor_axis[b][0] for b in anchor_bits],
            axis=0,
        )

        anc_dct_axis = np.stack(
            [new_anchor_axis[b][2] for b in anchor_bits],
            axis=0,
        )

        for m_idx in range(M):
            if enforce_recall_bit_monotone:
                y = np.empty(P, dtype=np.float64)
                w = np.ones(P, dtype=np.float64)

                for ii, b in enumerate(non_anchor_bits):
                    y[pos[b]] = rec_mat[ii, m_idx]
                    w[pos[b]] = 1.0

                for ai, ab in enumerate(anchor_bits):
                    y[pos[ab]] = float(np.clip(anc_rec_axis[ai, m_idx], 0.0, 1.0))
                    w[pos[ab]] = float(anchor_weight)

                y_iso = _pava_increasing(y, w)

                for ii, b in enumerate(non_anchor_bits):
                    rec_mat[ii, m_idx] = float(np.clip(y_iso[pos[b]], 0.0, 1.0))

            if enforce_dct_bit_monotone:
                y = np.empty(P, dtype=np.float64)
                w = np.ones(P, dtype=np.float64)

                for ii, b in enumerate(non_anchor_bits):
                    y[pos[b]] = dct_mat[ii, m_idx]
                    w[pos[b]] = 1.0

                for ai, ab in enumerate(anchor_bits):
                    y[pos[ab]] = float(np.clip(anc_dct_axis[ai, m_idx], 1e-12, None))
                    w[pos[ab]] = float(anchor_weight)

                y_iso = _pava_increasing(y, w)

                for ii, b in enumerate(non_anchor_bits):
                    dct_mat[ii, m_idx] = float(np.clip(y_iso[pos[b]], 1e-12, None))

        df_non["recall"] = rec_mat.reshape(-1).astype(float)
        df_non["DCT"] = dct_mat.reshape(-1).astype(float)
        df_non["QPS"] = qps_mat.reshape(-1).astype(float)

        if enforce_within_bit_monotone:
            fixed = []

            for b, gdf in df_non.groupby("bit", sort=False):
                gdf = gdf.sort_values("nprobe").reset_index(drop=True)

                r, q, d = _enforce_within_bit_monotone(
                    gdf["recall"].to_numpy(float),
                    gdf["QPS"].to_numpy(float),
                    gdf["DCT"].to_numpy(float),
                )

                gdf["recall"] = r
                gdf["QPS"] = q
                gdf["DCT"] = d

                fixed.append(gdf)

            df_non = pd.concat(fixed, ignore_index=True)

        df_out = pd.concat(
            [df_non] + [anchor_out[b] for b in anchor_bits],
            ignore_index=True,
        )

    df_out = df_out.sort_values(["bit", "nprobe"]).reset_index(drop=True)
    df_out.to_csv(out_csv_path, index=False)

def _load_dcc_file(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if str(c).startswith('c')]
    nprobes = df['nprobe'].to_numpy(dtype=int)
    X = df[cols].to_numpy(dtype=np.float64)  # (M, Nc)
    order = np.argsort(nprobes)
    return nprobes[order], X[order], cols

def _save_dcc_file_int(path, nprobes, X_int, cols):
    df = pd.DataFrame(X_int, columns=cols)
    df.insert(0, 'nprobe', nprobes.astype(int))
    df.to_csv(path, index=False)

def _enforce_dcc_monotone_in_nprobe(X):
    return np.maximum.accumulate(X, axis=0)

def _interp_rows_vectorized(n_old, X_old, n_new):
    """
    Vectorized linear interpolation.
    n_old: (M,), ascending
    X_old: (M,Nc)
    n_new: (M2,), ascending
    -> X_new: (M2,Nc)
    """
    n_old = np.asarray(n_old, dtype=np.float64)
    n_new = np.asarray(n_new, dtype=np.float64)
    M, Nc = X_old.shape

    idx_r = np.searchsorted(n_old, n_new, side="left")
    idx_r = np.clip(idx_r, 0, M - 1)
    idx_l = np.clip(idx_r - 1, 0, M - 1)

    n_l = n_old[idx_l]
    n_r = n_old[idx_r]
    denom = (n_r - n_l)
    denom = np.where(denom == 0, 1.0, denom)
    t = (n_new - n_l) / denom  # (M2,)

    X_l = X_old[idx_l, :]  # (M2,Nc)
    X_r = X_old[idx_r, :]
    return (1.0 - t[:, None]) * X_l + t[:, None] * X_r

def adjust_dcc_data(
    old_dir: str,
    new_anchor_dir: str,
    bits_all: list[int],
    anchor_bits: list[int],
    out_dir: str,
    *,
    ref_axis_bit: int,
    inactive_clusters=None,
    k_clip=1.2,
    weight_transform="sqrt",
    eps_mode="fixed",
    eps_fixed=1.0,
    eps_q=0.01,
    eps_min=1e-6,
    eps_max=1e3,
    clip_ratio=(1e-3, 1e3),
    cluster_block: int = 4096,
    use_float32: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)
    bits_all = list(bits_all)
    anchor_bits = list(anchor_bits)

    # --- 0) axis ---
    ref_path = os.path.join(new_anchor_dir, f"DCC_bit{ref_axis_bit}.csv")
    if not os.path.isfile(ref_path):
        ref_axis_bit = anchor_bits[len(anchor_bits) // 2]
        ref_path = os.path.join(new_anchor_dir, f"DCC_bit{ref_axis_bit}.csv")

    n_axis, X_ref, cols_ref = _load_dcc_file(ref_path)
    axis_nprobes = n_axis.astype(int)
    Nc = len(cols_ref)

    # --- inactive mask ---
    if inactive_clusters is None:
        inactive_clusters = np.zeros(Nc, dtype=bool)
    else:
        inactive_clusters = np.asarray(inactive_clusters, dtype=bool).reshape(-1)
        if inactive_clusters.size != Nc:
            raise ValueError(f"inactive_clusters size mismatch: got {inactive_clusters.size}, expected {Nc}")

    # --- 1) freeze anchors: copy ---
    for b in anchor_bits:
        src = os.path.join(new_anchor_dir, f"DCC_bit{b}.csv")
        if not os.path.isfile(src):
            raise ValueError(f"anchor DCC file missing: {src}")
        pd.read_csv(src).to_csv(os.path.join(out_dir, f"DCC_bit{b}.csv"), index=False)

    # --- 2) load & align old for all bits (dict) ---
    old_aligned = {}
    for b in bits_all:
        old_path = os.path.join(old_dir, f"DCC_bit{b}.csv")
        n1, X1, cols = _load_dcc_file(old_path)
        if cols != cols_ref:
            raise ValueError("DCC columns mismatch (cluster order/count).")
        X1 = np.where(np.isfinite(X1), X1, 0.0)
        X1 = np.maximum(X1, 0.0)
        X1 = _enforce_dcc_monotone_in_nprobe(X1)
        X1a = _interp_rows_vectorized(n1, X1, axis_nprobes)
        X1a = _enforce_dcc_monotone_in_nprobe(X1a)
        old_aligned[b] = X1a

    # --- 3) load & align new anchors (dict) ---
    new_anchor_axis = {}
    for b in anchor_bits:
        new_path = os.path.join(new_anchor_dir, f"DCC_bit{b}.csv")
        n2, X2, cols = _load_dcc_file(new_path)
        if cols != cols_ref:
            raise ValueError("DCC columns mismatch in new anchors.")
        X2 = np.where(np.isfinite(X2), X2, 0.0)
        X2 = np.maximum(X2, 0.0)
        X2 = _enforce_dcc_monotone_in_nprobe(X2)
        X2a = _interp_rows_vectorized(n2, X2, axis_nprobes)
        X2a = _enforce_dcc_monotone_in_nprobe(X2a)
        new_anchor_axis[b] = X2a

    # --- eps selection ---
    if eps_mode == "fixed":
        eps = float(eps_fixed)
    elif eps_mode == "quantile":
        vals = []
        for b in anchor_bits:
            X = new_anchor_axis[b]
            Xv = X[:, ~inactive_clusters].ravel()
            Xv = Xv[np.isfinite(Xv)]
            if Xv.size:
                vals.append(Xv)
        if len(vals) == 0:
            eps = float(eps_fixed)
        else:
            vv = np.maximum(np.concatenate(vals, axis=0), 0.0)
            eps = float(np.quantile(vv, eps_q))
    else:
        raise ValueError("eps_mode must be 'fixed' or 'quantile'")
    eps = float(np.clip(eps, eps_min, eps_max))

    dtype = np.float32 if use_float32 else np.float64
    eps_t = dtype(eps)

    def logp(x):
        x = np.asarray(x, dtype=dtype)
        return np.log(np.maximum(x, 0.0) + eps_t)

    def expm(y):
        y = np.asarray(y, dtype=dtype)
        return np.exp(np.clip(y, dtype(-50.0), dtype(50.0))) - eps_t

    _ = weight_transform

    # --- prepare bit lists ---
    non_anchor_bits = [b for b in bits_all if b not in anchor_bits]
    non_anchor_bits_sorted = sorted(non_anchor_bits)

    A = len(anchor_bits)
    Bb = np.asarray(non_anchor_bits_sorted, dtype=np.float64)   # (B,)
    anchor_b = np.asarray(anchor_bits, dtype=np.float64)        # (A,)
    bc = anchor_b - anchor_b.mean()
    denom = float(np.sum(bc * bc) + 1e-12)
    b_mean = float(anchor_b.mean())

    # --- stack LOG_OLD for non-anchor bits: (B,M,Nc) ---
    # Stack once to avoid repeated dict lookups inside the m loop.
    X_old_non = np.stack([old_aligned[b].astype(dtype, copy=False) for b in non_anchor_bits_sorted], axis=0)
    LOG_OLD_NON = logp(X_old_non)   # (B,M,Nc)

    # output array
    X_out_non = np.empty_like(X_old_non, dtype=dtype)

    # --- anchors: build old/new stacks for computation, shape (A,M,Nc) ---
    X_old_anc = np.stack([old_aligned[b].astype(dtype, copy=False) for b in anchor_bits], axis=0)
    X_new_anc = np.stack([new_anchor_axis[b].astype(dtype, copy=False) for b in anchor_bits], axis=0)
    LOG_OLD_ANC = logp(X_old_anc)
    LOG_NEW_ANC = logp(X_new_anc)

    # --- clip range in delta_log ---
    dlo = float(np.log(clip_ratio[0]))
    dhi = float(np.log(clip_ratio[1]))
    dlo_t = dtype(dlo)
    dhi_t = dtype(dhi)

    M_axis = len(axis_nprobes)

    # =========================================================
    # Y(A,M,Cb) -> a(M,Cb),k(M,Cb) -> delta(B,M,Cb) -> X_out(B,M,Cb)
    # =========================================================
    for c0 in range(0, Nc, int(cluster_block)):
        c1 = min(Nc, c0 + int(cluster_block))
        sl = slice(c0, c1)

        # Y: (A,M,Cb) = log(new+eps)-log(old+eps)
        Y = np.clip(LOG_NEW_ANC[:, :, sl] - LOG_OLD_ANC[:, :, sl], dlo_t, dhi_t).astype(np.float64)  # float64 improves fit stability
        # k(M,Cb)
        k = (bc[:, None, None] * Y).sum(axis=0) / denom
        k = np.clip(k, -k_clip, k_clip)
        # a(M,Cb)
        a = Y.mean(axis=0) - k * b_mean

        # delta: (B,M,Cb) = a + Bb*k
        delta = a[None, :, :] + Bb[:, None, None] * k[None, :, :]
        delta = np.clip(delta, dlo, dhi).astype(dtype)

        # apply: exp( log_old + delta ) - eps
        X_out_non[:, :, sl] = expm(LOG_OLD_NON[:, :, sl] + delta)

    # --- hard constraint: inactive clusters to 0 ---
    if np.any(inactive_clusters):
        X_out_non[:, :, inactive_clusters] = 0.0

    # --- write back per bit (IO dominates here) ---
    for i, b in enumerate(non_anchor_bits_sorted):
        Xb = X_out_non[i]
        Xb = np.where(np.isfinite(Xb), Xb, 0.0)
        Xb = np.maximum(Xb, 0.0)
        Xb = _enforce_dcc_monotone_in_nprobe(Xb)
        Xb_int = np.floor(Xb).astype(np.int64)
        _save_dcc_file_int(os.path.join(out_dir, f"DCC_bit{b}.csv"), axis_nprobes, Xb_int, cols_ref)

def _nearest_indices(sorted_arr, queries):
    arr = np.asarray(sorted_arr)
    q = np.asarray(queries)

    pos = np.searchsorted(arr, q, side="left")
    pos = np.clip(pos, 0, arr.size - 1)

    left = np.clip(pos - 1, 0, arr.size - 1)

    choose_left = np.abs(arr[left] - q) <= np.abs(arr[pos] - q)
    return np.where(choose_left, left, pos)

def load_cluster_weights_from_dcc(
    dcc_dir: str,
    bit: int,
    *,
    mode="single",
    nprobe=None,
    nprobes=None,
    transform="sqrt",
    normalize="mean1",
    eps=1e-12,
) -> np.ndarray:
    """
    Read DCC_bit{bit}.csv and return cluster_weights with shape (Nc,).
    """
    path = os.path.join(dcc_dir, f"DCC_bit{bit}.csv")
    df = pd.read_csv(path)

    cols = [c for c in df.columns if str(c).startswith("c")]
    if not cols:
        raise ValueError(f"No cluster columns found in {path}")

    df = df.sort_values("nprobe").reset_index(drop=True)

    nprobe_arr = df["nprobe"].to_numpy(dtype=int)
    X = df[cols].to_numpy(dtype=np.float64)

    if mode == "single":
        if nprobe is None:
            raise ValueError("mode='single' requires nprobe; DC_nprobe is recommended.")
        row = int(_nearest_indices(nprobe_arr, int(nprobe)))
        w = X[row, :].copy()

    elif mode == "sum":
        if nprobes is None:
            w = np.sum(X, axis=0)
        else:
            idxs = _nearest_indices(nprobe_arr, np.asarray(nprobes, dtype=int))
            w = np.sum(X[idxs, :], axis=0)
    else:
        raise ValueError("mode must be 'single' or 'sum'")

    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 0.0)

    if transform == "sqrt":
        w = np.sqrt(w)
    elif transform == "log1p":
        w = np.log1p(w)
    elif transform == "none":
        pass
    else:
        raise ValueError("transform must be 'none'|'sqrt'|'log1p'")

    if normalize == "sum1":
        s = float(np.sum(w))
        w = w / (s + eps)
    elif normalize == "mean1":
        m = float(np.mean(w))
        w = w / (m + eps)
    elif normalize == "max1":
        mx = float(np.max(w))
        w = w / (mx + eps)
    elif normalize == "none":
        pass
    else:
        raise ValueError("normalize must be 'none'|'sum1'|'mean1'|'max1'")

    return w

def copy_folder_contents(src, dst):
    os.makedirs(dst, exist_ok=True)

    for item in os.listdir(src):
        src_item = os.path.join(src, item)
        dst_item = os.path.join(dst, item)

        if os.path.isdir(src_item):
            shutil.copytree(src_item, dst_item)
        else:
            shutil.copy(src_item, dst_item)
