import os
import json
import glob
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import pandas as pd
import time

def _pav_fit(y: np.ndarray, w: Optional[np.ndarray] = None, increasing: bool = True) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return y.copy()
    if w is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(w, dtype=float)

    s = 1.0 if increasing else -1.0
    y = s * y

    avg, wsum, idxs = [], [], []
    y_hat = np.empty_like(y)
    for i in range(n):
        avg.append(y[i]); wsum.append(w[i]); idxs.append(i)
        while len(avg) >= 2 and avg[-2] > avg[-1] + 1e-18:
            a2, a1 = avg.pop(), avg.pop()
            w2, w1 = wsum.pop(), wsum.pop()
            j2, j1 = idxs.pop(), idxs.pop()
            anew = (a1*w1 + a2*w2)/(w1+w2)
            avg.append(anew); wsum.append(w1+w2); idxs.append(j2)
    start = 0
    for a, j in zip(avg, idxs):
        y_hat[start:j+1] = a
        start = j + 1
    return s * y_hat


def _isotonic_fit_on_x(
    x: np.ndarray, y: np.ndarray, *, increasing: bool, use_sklearn: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size == 0:
        return x, y
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    uniq_x = [xs[0]]; agg_y = [[ys[0]]]
    for i in range(1, xs.size):
        if abs(xs[i]-uniq_x[-1]) < 1e-12:
            agg_y[-1].append(ys[i])
        else:
            uniq_x.append(xs[i]); agg_y.append([ys[i]])
    xu = np.array(uniq_x, float)
    yu = np.array([np.mean(v) for v in agg_y], float)

    if use_sklearn:
        try:
            from sklearn.isotonic import IsotonicRegression
            ir = IsotonicRegression(increasing=increasing, out_of_bounds="clip")
            yf = ir.fit_transform(xu, yu)
            return xu, yf
        except Exception:
            pass
    yf = _pav_fit(yu, increasing=increasing)
    return xu, yf

def _eval_monotone_curve(
    x_sorted: np.ndarray, y_sorted: np.ndarray, xq: np.ndarray,
    *, use_pchip: bool = True, extrapolation: str = "linear"
) -> np.ndarray:
    x_sorted = np.asarray(x_sorted, float)
    y_sorted = np.asarray(y_sorted, float)
    xq = np.asarray(xq, float)

    if x_sorted.size == 0:
        return np.full_like(xq, np.nan, float)
    if x_sorted.size == 1:
        return np.full_like(xq, y_sorted[0], float)

    inside = (xq >= x_sorted[0]) & (xq <= x_sorted[-1])
    out    = np.empty_like(xq, float)

    if use_pchip:
        from scipy.interpolate import PchipInterpolator
        pchip = PchipInterpolator(x_sorted, y_sorted, extrapolate=False)
        out[inside] = pchip(xq[inside])
    else:
        out[inside] = np.interp(xq[inside], x_sorted, y_sorted)

    left_mask  = xq < x_sorted[0]
    right_mask = xq > x_sorted[-1]

    if not left_mask.any() and not right_mask.any():
        return out

    if extrapolation == "flat":
        out[left_mask]  = y_sorted[0]
        out[right_mask] = y_sorted[-1]
        return out

    if use_pchip:
        from scipy.interpolate import PchipInterpolator
        pchip = PchipInterpolator(x_sorted, y_sorted, extrapolate=True)

    if extrapolation in ("linear", "bounded"):
        if use_pchip:
            dy_dx_left  = float(pchip.derivative()(x_sorted[0]))
            dy_dx_right = float(pchip.derivative()(x_sorted[-1]))
        else:
            dy_dx_left  = (y_sorted[1]-y_sorted[0])/(x_sorted[1]-x_sorted[0])
            dy_dx_right = (y_sorted[-1]-y_sorted[-2])/(x_sorted[-1]-x_sorted[-2])

        out[left_mask]  = y_sorted[0]  + dy_dx_left  * (xq[left_mask]  - x_sorted[0])
        out[right_mask] = y_sorted[-1] + dy_dx_right * (xq[right_mask] - x_sorted[-1])

        if extrapolation == "bounded":
            lo, hi = float(y_sorted.min()), float(y_sorted.max())
            np.clip(out, lo, hi, out=out)
        return out

    if extrapolation == "pchip":
        out[left_mask]  = pchip(xq[left_mask])
        out[right_mask] = pchip(xq[right_mask])
        return out

    raise ValueError("extrapolation must be one of {'linear','flat','pchip','bounded'}")

def _fit_one_bit_models(
    df_probe_bit: pd.DataFrame,
    df_dcc_bit: pd.DataFrame,
    *,
    use_sklearn: bool = True,
    logy_qps: bool = False,
    logy_dct: bool = True,
    logy_dcc: bool = True,
) -> Dict:
    assert 'bit' in df_probe_bit.columns
    bit_val = int(df_probe_bit['bit'].iloc[0])
    if 'nprobe' not in df_dcc_bit.columns:
        raise ValueError(f"[bit={bit_val}] DCC CSV is missing the nprobe column.")

    merged = pd.merge(df_probe_bit, df_dcc_bit, on='nprobe', how='inner')
    if merged.empty:
        raise ValueError(f"[bit={bit_val}] Merged result is empty; check whether nprobe values match.")

    cluster_cols = [c for c in merged.columns if c.startswith('c')]
    if not cluster_cols:
        raise ValueError(f"[bit={bit_val}] DCC file is missing cluster columns (c0...).")

    merged = merged.sort_values('recall', kind='mergesort').reset_index(drop=True)
    x_rec_all = merged['recall'].to_numpy(float)
    recall_grid = np.unique(x_rec_all)

    y_qps = merged['QPS'].to_numpy(float)
    yq_in = np.log1p(np.maximum(y_qps, 0)) if logy_qps else y_qps
    x_qps, y_qps_iso = _isotonic_fit_on_x(x_rec_all, yq_in, increasing=False, use_sklearn=use_sklearn)

    y_dct = merged['DCT'].to_numpy(float)
    yd_in = np.log1p(np.maximum(y_dct, 0)) if logy_dct else y_dct
    x_dct, y_dct_iso = _isotonic_fit_on_x(x_rec_all, yd_in, increasing=True, use_sklearn=use_sklearn)

    y_nprobe = merged['nprobe'].to_numpy(float)
    x_nprobe, y_nprobe_iso = _isotonic_fit_on_x(x_rec_all, y_nprobe, increasing=True, use_sklearn=use_sklearn)

    Nc = len(cluster_cols)
    dcc_iso_x = None
    dcc_iso_list = []
    for col in cluster_cols:
        y = merged[col].to_numpy(float)
        yz = np.log1p(np.maximum(y, 0)) if logy_dcc else y
        x_dcc, y_dcc_iso = _isotonic_fit_on_x(x_rec_all, yz, increasing=True, use_sklearn=use_sklearn)
        if dcc_iso_x is None:
            dcc_iso_x = x_dcc
        dcc_iso_list.append((x_dcc.astype(np.float64, copy=False), y_dcc_iso.astype(np.float64, copy=False)))

    from math import isfinite
    def _to_grid(xu, yu_iso, grid, logy):
        vals = _eval_monotone_curve(xu, yu_iso, grid, use_pchip=True, extrapolation="linear")
        return (np.expm1(vals) if logy else vals).astype(np.float32)

    qps_fit_on_grid = _to_grid(x_qps, y_qps_iso, recall_grid, logy_qps)
    dct_fit_on_grid = _to_grid(x_dct, y_dct_iso, recall_grid, logy_dct)
    nprobe_fit_on_grid = _to_grid(x_nprobe, y_nprobe_iso, recall_grid, False)

    dcc_fit_on_grid = np.zeros((Nc, recall_grid.size), np.float32)
    for i, (xu_i, yu_i) in enumerate(dcc_iso_list):
        dcc_fit_on_grid[i, :] = _to_grid(xu_i, yu_i, recall_grid, logy_dcc)


    return {
        "bit": bit_val,
        "recall_grid": recall_grid.astype(np.float32, copy=False),
        "nprobe_fit": nprobe_fit_on_grid.astype(np.float32, copy=False),
        "qps_fit": qps_fit_on_grid,
        "dct_fit": dct_fit_on_grid,
        "dcc_fit": dcc_fit_on_grid,       # (Nc, M)
        "cluster_cols": cluster_cols,
        "meta_flags": {
            "logy_qps": bool(logy_qps),
            "logy_dct": bool(logy_dct),
            "logy_dcc": bool(logy_dcc),
            "stored_domain": "original",
        }
    }

def build_and_save_models(
    probe_csv_path: str,
    dcc_dir: str,
    out_dir: str,
    allowed_bits: Optional[Iterable[int]] = None,
    use_sklearn: bool = True,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(probe_csv_path)
    need_cols = {'bit', 'nprobe', 'recall', 'QPS', 'DCT'}
    missing = need_cols - set(df.columns)
    if missing:
        raise ValueError(f"probe csv is missing columns: {missing}")

    df['bit'] = df['bit'].astype(int)
    bits_in_probe = sorted(df['bit'].unique().tolist())

    if allowed_bits is not None:
        allowed_bits = sorted(set(int(b) for b in allowed_bits))
        bits = [b for b in bits_in_probe if b in allowed_bits]
    else:
        bits = bits_in_probe

    bit_files = {}
    for b in bits:
        f = os.path.join(dcc_dir, f"DCC_bit{b}.csv")
        if os.path.exists(f):
            bit_files[b] = f

    if not bit_files:
        raise ValueError("No DCC_bit{b}.csv file for any bit was found under the dcc directory.")

    meta_all = {"bits": [], "items": []}

    for b, fpath in bit_files.items():
        df_bit = df[df['bit'] == b].copy()
        df_dcc = pd.read_csv(fpath)

        model = _fit_one_bit_models(df_bit, df_dcc, use_sklearn=use_sklearn)

        npz_path = os.path.join(out_dir, f"bit_{b:02d}.npz")
        np.savez_compressed(
            npz_path,
            recall_grid=model["recall_grid"],
            nprobe_fit=model["nprobe_fit"],
            qps_fit=model["qps_fit"],
            dct_fit=model["dct_fit"],
            dcc_fit=model["dcc_fit"],   # (Nc, M)
        )

        meta_path = os.path.join(out_dir, f"bit_{b:02d}.meta.json")
        meta_bit = {
            "bit": b,
            "npz": os.path.basename(npz_path),
            "Nc": int(model["dcc_fit"].shape[0]),
            "meta_flags": model["meta_flags"]
        }
        with open(meta_path, "w", encoding="utf-8") as fo:
            json.dump(meta_bit, fo, ensure_ascii=False, indent=2)

        meta_all["bits"].append(b)
        meta_all["items"].append({
            "bit": b,
            "npz": os.path.basename(npz_path),
            "meta": os.path.basename(meta_path),
        })

    meta_all["bits"] = sorted(meta_all["bits"])
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fo:
        json.dump(meta_all, fo, ensure_ascii=False, indent=2)

class RecallCurveBank:
    def __init__(
        self,
        out_dir: str,
        *,
        use_pchip: bool = True,
        extrapolation: str = "linear",   # "linear" | "flat" | "pchip" | "bounded"
    ):
        import os, json
        self.out_dir = out_dir
        meta_path = os.path.join(out_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Could not find {meta_path}; run build_and_save_models first.")
        with open(meta_path, "r", encoding="utf-8") as fi:
            self.meta_all = json.load(fi)

        self._bits = sorted(self.meta_all.get("bits", []))
        self._per_bit = {}
        self._use_pchip = bool(use_pchip)
        self._extrap = extrapolation
        self._pchip_cache = {}  # (bit, metric, cluster_idx|None) -> PchipInterpolator

        for item in self.meta_all.get("items", []):
            b = int(item["bit"])
            npz_path = os.path.join(out_dir, item["npz"])
            meta_path_bit = os.path.join(out_dir, item["meta"])
            with np.load(npz_path) as npz:
                data = {k: npz[k] for k in npz.files}
            with open(meta_path_bit, "r", encoding="utf-8") as fi:
                meta_bit = json.load(fi)

            pack = {
                **data,
                "Nc": int(meta_bit.get("Nc", data["dcc_fit"].shape[0])),
                "meta_flags": meta_bit.get("meta_flags", {
                    "logy_qps": False, "logy_dct": False, "logy_dcc": False, "stored_domain": "original"
                }),
            }
            self._per_bit[b] = pack

    def available_bits(self) -> List[int]:
        return list(self._bits)

    def _get_bit_pack(self, bit: int) -> Dict:
        if bit not in self._per_bit:
            raise KeyError(f"bit={bit} is not loaded. Available bits: {self._bits}")
        return self._per_bit[bit]

    def _get_pchip(self, bit: int, metric: str, cluster_idx: Optional[int] = None):
        key = (bit, metric, None if cluster_idx is None else int(cluster_idx))
        if key in self._pchip_cache:
            return self._pchip_cache[key]

        from scipy.interpolate import PchipInterpolator

        pack = self._get_bit_pack(bit)
        x = pack["recall_grid"].astype(float)

        if metric == "qps":
            y = pack["qps_fit"].astype(float)
        elif metric == "dct":
            y = pack["dct_fit"].astype(float)
        elif metric == "nprobe":
            y = pack["nprobe_fit"].astype(float)
        elif metric == "dcc":
            if cluster_idx is None:
                raise ValueError("cluster_idx cannot be empty for DCC curves")
            y = pack["dcc_fit"][int(cluster_idx), :].astype(float)
        else:
            raise ValueError("metric must be one of {'qps','dct','nprobe','dcc'}")

        try:
            p = PchipInterpolator(x, y, extrapolate=False)
        except Exception:
            p = None

        self._pchip_cache[key] = p
        return p

    def _eval_metric(self, bit: int, metric: str, recall: np.ndarray, cluster_idx: Optional[int] = None) -> np.ndarray:
        pack = self._get_bit_pack(bit)
        x = pack["recall_grid"].astype(float)
        if metric == "qps":
            y = pack["qps_fit"].astype(float)
        elif metric == "dct":
            y = pack["dct_fit"].astype(float)
        elif metric == "nprobe":
            y = pack["nprobe_fit"].astype(float)
        elif metric == "dcc":
            if cluster_idx is None:
                raise ValueError("cluster_idx cannot be empty for DCC curves")
            y = pack["dcc_fit"][int(cluster_idx), :].astype(float)
        else:
            raise ValueError("metric must be one of {'qps','dct','nprobe','dcc'}")

        p = self._get_pchip(bit, metric, cluster_idx)
        if p is not None:
            inside = (recall >= x[0]) & (recall <= x[-1])
            out = np.empty_like(recall, float)
            out[inside]  = p(recall[inside])
            out[~inside] = _eval_monotone_curve(x, y, recall[~inside], use_pchip=True, extrapolation=self._extrap)
            return out
        else:
            return _eval_monotone_curve(x, y, recall, use_pchip=False, extrapolation=self._extrap)

    def estimate_qps(self, bit: int, recall: np.ndarray) -> np.ndarray:
        recall = np.asarray(recall, float)
        y = self._eval_metric(bit, "qps", recall, None)
        return np.maximum(y, 0.0)

    def estimate_dct(self, bit: int, recall: np.ndarray) -> np.ndarray:
        recall = np.asarray(recall, float)
        y = self._eval_metric(bit, "dct", recall, None)
        return np.maximum(y, 0.0)

    def estimate_nprobe(self, bit: int, recall: np.ndarray) -> np.ndarray:
        recall = np.asarray(recall, float)
        y = self._eval_metric(bit, "nprobe", recall, None)

        pack = self._get_bit_pack(bit)
        max_nprobe = float(np.nanmax(pack["nprobe_fit"]))

        y = np.maximum(y, 1.0)
        y = np.minimum(y, max_nprobe)

        return np.rint(y).astype(int)

    def estimate_dcc(self, bit: int, recall: np.ndarray, cluster_idx: int) -> np.ndarray:
        recall = np.asarray(recall, float)
        y = self._eval_metric(bit, "dcc", recall, int(cluster_idx))
        return np.maximum(y, 0.0)

    def estimate_dcc_many(self, bit: int, recall: np.ndarray, cluster_indices: Iterable[int]) -> np.ndarray:
        idxs = np.asarray(list(cluster_indices), int)
        out = np.zeros((idxs.size, np.asarray(recall).size), float)
        for i, cid in enumerate(idxs):
            out[i, :] = self.estimate_dcc(bit, recall, int(cid))
        return out

if __name__ == "__main__":
    dataset_name = 'msong'
    root_dataset_dir = f'./data/{dataset_name}'
    probe_csv = os.path.join(root_dataset_dir, 'probe_query_record.csv')
    dcc_dir   = os.path.join(root_dataset_dir, f'{dataset_name}_clusters_DCC_by_bit')
    curve_formula_dir   = os.path.join(root_dataset_dir, f'{dataset_name}_curve_formula_by_bit')

    fitting_time_json_path = os.path.join(root_dataset_dir, "fitting_time.json")

    time_record = {}

    t1 = time.time()
    build_and_save_models(
        probe_csv_path=probe_csv,
        dcc_dir=dcc_dir,
        out_dir=curve_formula_dir,
        allowed_bits=range(1, 10),
        use_sklearn=True
    )
    print("[OK] Generated bit_{b}.npz / .meta.json and meta.json")
    t2 = time.time()

    time_record[dataset_name] = {"fitting_time": t2-t1}
    with open(fitting_time_json_path, "w", encoding="utf-8") as f:
        json.dump(time_record, f, indent=4, ensure_ascii=False)

    bank = RecallCurveBank(curve_formula_dir, use_pchip=True, extrapolation="linear")
    print("Available bits:", bank.available_bits())

    qps_lis = []
    nprobe_lis = []

    r = np.array([0.9,0.95,0.99], dtype=float)
    for b in bank.available_bits():
        qps = bank.estimate_qps(b, r)
        nprobe = bank.estimate_nprobe(b, r)

        qps_lis.append(qps)
        nprobe_lis.append(nprobe)

    print("qps_lis:", qps_lis)
    print("nprobe_lis:", nprobe_lis)
