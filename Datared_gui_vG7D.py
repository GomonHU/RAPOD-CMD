import io
import itertools
import random
from typing import Tuple
from warnings import simplefilter

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import streamlit as st
from joblib import Parallel, delayed
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.stats import entropy, gaussian_kde
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

params = {"ytick.color": "gray",
          "xtick.color": "gray",
          "axes.labelcolor": "gray",
          "axes.edgecolor": "gray"}
plt.rcParams.update(params)

REQUIRED_COLUMNS = ["Type", "Path", "Xmlid", "Point", "ErrF", "ExE", "Force"]
HELPER_COLUMNS = {"ErrSign", "_row"}          # internal columns, never offered as parameters


# --- DATA LOADING / PREPROCESSING ---
@st.cache_data(show_spinner=False)
def load_csv(data: bytes, **kwargs) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), **kwargs)


def prune_outliers(df: pd.DataFrame, cols, multiplier: float = 3.0) -> Tuple[pd.DataFrame, int]:
    """IQR outlier pruning on the given columns. Rows with Force == 1 are never removed."""
    if len(cols) == 0 or df.empty:
        return df, 0
    mask = pd.Series(True, index=df.index)
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            mask &= s.between(q1 - multiplier * iqr, q3 + multiplier * iqr) | s.isna()
    if "Force" in df.columns:
        mask |= (df["Force"] == 1)
    kept = df[mask]
    return kept, len(df) - len(kept)


def normalize_ids(df: pd.DataFrame) -> pd.DataFrame:
    """The whole pipeline relies on ID == positional row index. Enforce it."""
    df = df.reset_index(drop=True)
    df["ID"] = df.index
    return df


# --- DISCRETIZATION MATHEMATICS ENGINE ---
def equal_frequency_binning(series: pd.Series, n_bins: int) -> pd.Series:
    valid = series.dropna()
    if len(valid) == 0 or valid.nunique() == 1:
        return pd.Series(0, index=series.index)
    rank = valid.rank(method='min')
    bin_edges = np.linspace(1, len(valid) + 1, n_bins + 1)
    bins = pd.cut(rank, bins=bin_edges, labels=False, include_lowest=True)
    result = pd.Series(bins, index=valid.index).reindex(series.index)
    return result.fillna(0).astype(int)


def equal_sum_bins_simple(x, n_bins):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    cumsum = np.cumsum(x[order])
    total = cumsum[-1]
    targets = np.linspace(total / n_bins, total, n_bins, endpoint=True)
    bin_edges_cum = np.searchsorted(cumsum, targets, side='right')
    bins = np.zeros_like(x, dtype=int)
    bins[order] = np.digitize(np.arange(len(x)), bin_edges_cum)
    return np.clip(bins, 0, n_bins - 1)


def transform_column(values: pd.Series, scale: str, sim_lt_exp, SL_cutoff: float) -> np.ndarray:
    """Vectorized scale transform followed by [0, 1] normalization."""
    x = values.to_numpy(dtype=float)
    pos = x > 0
    if scale == "rec":
        out = np.divide(1.0, x, out=np.zeros_like(x), where=(x != 0))
    elif scale == "log":
        out = np.zeros_like(x)
        out[pos] = np.log(x[pos])
    elif scale in ("signlog", "symsignlog"):
        out = np.full_like(x, float(SL_cutoff))
        out[pos] = np.maximum(SL_cutoff, np.log(x[pos]))
        out[sim_lt_exp] *= -1.0
    else:
        out = x.copy()

    if scale == "symsignlog":
        # Symmetric around zero: 0 always maps to 0.5
        M = np.nanmax(np.abs(out)) if len(out) else 0.0
        pmin, denom = -M, 2.0 * M
    else:
        pmin = np.nanmin(out) if len(out) else 0.0
        denom = (np.nanmax(out) - pmin) if len(out) else 0.0
    return (out - pmin) / (denom if denom != 0 else 1.0)


def _maybe_pca(coords_raw: np.ndarray, use_pca: bool, pca_components):
    if not use_pca or coords_raw.shape[1] <= 1 or coords_raw.shape[0] < 2:
        return coords_raw
    if isinstance(pca_components, float) and 0.0 < pca_components < 1.0:
        pca = PCA(n_components=pca_components, svd_solver="full", random_state=42)
    else:
        n_comp = min(int(pca_components), coords_raw.shape[1], coords_raw.shape[0])
        pca = PCA(n_components=n_comp, random_state=42)
    return pca.fit_transform(coords_raw)


ENGINE_KMEANS = "KMeans + nearest point (fast)"
ENGINE_PAM = "True K-Medoids (FasterPAM)"
KMEDOIDS_ENGINES = [ENGINE_KMEANS, ENGINE_PAM]


def _kmeans_medoids(coords: np.ndarray, k: int):
    """KMeans, then snap each centroid to its nearest real point and re-assign points to those medoids."""
    km = KMeans(n_clusters=k, random_state=42, n_init=5).fit(coords)
    medoid_pos = np.unique(np.argmin(cdist(coords, km.cluster_centers_), axis=0))
    assignments = np.argmin(cdist(coords, coords[medoid_pos]), axis=1)
    return assignments, medoid_pos


def _nearest_two(Xs: np.ndarray, X: np.ndarray, med: np.ndarray):
    """For the rows Xs: index (into med) and distance of the nearest and second-nearest medoid."""
    D = cdist(Xs, X[med])
    rows = np.arange(len(Xs))
    if D.shape[1] == 1:
        return np.zeros(len(Xs), int), D[:, 0], np.full(len(Xs), -1), np.full(len(Xs), np.inf)
    two = np.argpartition(D, 1, axis=1)[:, :2]          # col 0 = nearest, col 1 = second nearest
    return two[:, 0], D[rows, two[:, 0]], two[:, 1], D[rows, two[:, 1]]


def _true_kmedoids(coords: np.ndarray, k: int, seed: int = 42, max_sweeps: int = 50):
    """
    True k-medoids: minimises the total distance of every point to its nearest medoid, where the
    medoids are actual data points. k-medoids++ initialisation followed by FasterPAM eager swaps
    (Schubert & Rousseeuw, 2021). Memory O(N*k): no full N x N distance matrix is built.
    Returns (assignments, medoid_positions) like _kmeans_medoids.
    """
    X = np.ascontiguousarray(coords, dtype=float)
    n = len(X)
    k = int(min(k, n))
    rng = np.random.default_rng(seed)

    if k == 1:   # exact: the point with the smallest total distance to all others
        totals = np.concatenate([cdist(X[s:s + 2048], X).sum(axis=1) for s in range(0, n, 2048)])
        med = np.array([int(np.argmin(totals))])
        return np.zeros(n, int), med

    # --- k-medoids++ initialisation ---
    med = [int(rng.integers(n))]
    dmin = cdist(X, X[med]).ravel()
    for _ in range(1, k):
        p = dmin ** 2
        if p.sum() > 0:
            c = int(rng.choice(n, p=p / p.sum()))
        else:   # all remaining points coincide with existing medoids
            c = int(rng.choice(np.setdiff1d(np.arange(n), med)))
        med.append(c)
        dmin = np.minimum(dmin, cdist(X, X[c:c + 1]).ravel())
    med = np.array(med)

    is_med = np.zeros(n, bool)
    is_med[med] = True
    near, dn, second, ds = _nearest_two(X, X, med)
    removal_loss = np.bincount(near, weights=ds - dn, minlength=k)
    tol = 1e-12 * max(dn.sum(), 1.0)

    # --- FasterPAM: cycle through candidates, apply the best swap for each as soon as it improves ---
    since_swap, xc, steps = 0, 0, 0
    while since_swap < n and steps < max_sweeps * n:
        steps += 1
        if not is_med[xc]:
            dc = cdist(X, X[xc:xc + 1]).ravel()
            closer = dc < dn
            between = (~closer) & (dc < ds)
            delta = removal_loss.copy()
            delta += np.bincount(near[closer], weights=(dn - ds)[closer], minlength=k)
            delta += np.bincount(near[between], weights=(dc - ds)[between], minlength=k)
            i = int(np.argmin(delta))
            if delta[i] + (dc - dn)[closer].sum() < -tol:
                is_med[med[i]] = False
                is_med[xc] = True
                med[i] = xc
                # only points whose nearest/second medoid changed need recomputing
                aff = (near == i) | (second == i) | (dc < ds)
                near[aff], dn[aff], second[aff], ds[aff] = _nearest_two(X[aff], X, med)
                removal_loss = np.bincount(near, weights=ds - dn, minlength=k)
                since_swap = 0
            else:
                since_swap += 1
        else:
            since_swap += 1
        xc = (xc + 1) % n

    return near, med


OLD_MISMATCH_DISTANCE = float(np.sqrt(2.0))   # unscaled one-hot: two columns flip by 1 -> distance sqrt(2)


def _onehot(frame: pd.DataFrame, discrete, mismatch_distance: float = OLD_MISMATCH_DISTANCE) -> pd.DataFrame:
    """
    One-hot encode the discrete parameters, scaled so that two points differing in ONE discrete
    parameter are `mismatch_distance` apart (continuous parameters span 0..1 each).
    """
    oh = pd.get_dummies(frame[discrete], columns=discrete, drop_first=False, dtype=float)
    return oh * (mismatch_distance / np.sqrt(2.0))


def _cluster_medoids(coords: np.ndarray, k: int, engine: str = ENGINE_KMEANS):
    if engine == ENGINE_PAM:
        return _true_kmedoids(coords, k)
    return _kmeans_medoids(coords, k)


def _hull_loss(pbase: np.ndarray, pred: np.ndarray) -> float:
    """1 - (hull volume of selection / hull volume of full set). 1-D handled as a range ratio."""
    try:
        if pbase.shape[1] == 1:
            full = np.ptp(pbase)
            red = np.ptp(pred) if len(pred) else 0.0
            return 1.0 - red / full if full > 0 else 1.0
        return 1.0 - ConvexHull(pred).volume / ConvexHull(pbase).volume
    except Exception:
        return 1.0


# E_xx of the energy distance depends only on the full data set, not on the selection.
# It is the O(N^2) part, so compute it once per configuration (per process) and reuse it.
_EXX_CACHE = {}


def _weighted_pairwise_mean(X: np.ndarray, w: np.ndarray, chunk: int = 2048) -> float:
    total = 0.0
    for s in range(0, len(X), chunk):
        total += w[s:s + chunk] @ cdist(X[s:s + chunk], X) @ w
    return float(total)


def cached_exx(X: np.ndarray, w: np.ndarray) -> float:
    X = np.ascontiguousarray(X, dtype=float)
    w = np.ascontiguousarray(w, dtype=float)
    key = (X.shape, hash(X.tobytes()), hash(w.tobytes()))
    if key not in _EXX_CACHE:
        if len(_EXX_CACHE) > 16:
            _EXX_CACHE.clear()
        _EXX_CACHE[key] = _weighted_pairwise_mean(X, w)
    return _EXX_CACHE[key]


def selection_weight_vector(dp_ids, dpSELECT: pd.DataFrame) -> np.ndarray:
    """Per-datapoint weight vector (aligned with dp_ids) for the selected subset; zero elsewhere."""
    vec = np.zeros(len(dp_ids))
    pos = pd.Index(dp_ids).get_indexer(dpSELECT['ID'].to_numpy())
    ok = pos >= 0
    vec[pos[ok]] = (dpSELECT['NW'].to_numpy() * dpSELECT['WTc'].to_numpy())[ok]
    return vec


def _all_three_selection(dp: pd.DataFrame) -> pd.DataFrame:
    """Per cell pick min/median/max points with weights that reproduce the cell's mean and RMS of SNEED."""
    picks = []
    for _, group in dp.groupby('CODE', dropna=False):
        s = group['SNEED']
        d_bar = s.mean()
        Delta2 = np.mean(s ** 2)
        d_min, d_max, d_med = s.min(), s.max(), s.median()
        idx_min, idx_max = s.idxmin(), s.idxmax()
        idx_med = (s - d_med).abs().idxmin()

        denom_min = (d_med - d_min) * (d_max - d_min)
        denom_max = (d_max - d_med) * (d_max - d_min)
        if denom_min != 0 and denom_max != 0:
            S1 = d_bar - d_med
            S2 = Delta2 - d_med ** 2
            w_min = (S2 - S1 * (d_max + d_med)) / denom_min
            w_max = (S2 - S1 * (d_min + d_med)) / denom_max
            w_med = 1.0 - w_min - w_max
        else:
            w_min = w_med = w_max = 1.0 / 3.0

        w = np.clip([w_min, w_med, w_max], 0.0, 1.0)
        w = w / w.sum() if w.sum() > 0 else np.full(3, 1.0 / 3.0)
        picks.extend(zip((idx_min, idx_med, idx_max), w))

    # The same row can be min/med/max at once (tiny cells): sum its weights instead of dropping them
    agg = pd.DataFrame(picks, columns=['idx', 'CODE_WEIGHT']).groupby('idx')['CODE_WEIGHT'].sum()
    agg = agg[agg > 1e-12]
    sel = dp.loc[agg.index].copy()
    sel['CODE_WEIGHT'] = agg.to_numpy()
    return sel


def run_discretization_core(mapped, discrete, ptypes, pcells, plog, e_check, local_df, local_fullp, local_sorter, local_sortrule, local_SL_cutoff, seg_strategy="Standard Grid", kmedoids_k=5, plain_medoids=False, direct_max_indices=None, fitness_method="Energy Distance Decay", D_max=0.5, use_pca=False, pca_components=2, rrmse_method="Points Average", stratified_kmedoids=False, kmedoids_engine=ENGINE_KMEANS, onehot_distance=OLD_MISMATCH_DISTANCE, pca_continuous_only=True):
    dw = pd.DataFrame(index=local_df.index)
    binned = {}

    dpX = local_df.groupby('Xmlid').size()
    dpt2 = local_df.filter(['Type', 'Xmlid']).drop_duplicates()
    dpTX = dpt2.groupby('Type')['Xmlid'].size()
    local_df_corr = 1.0 / (local_df['Xmlid'].map(dpX) * local_df['Type'].map(dpTX))

    sim_lt_exp = (local_df['Sim'] < local_df['Exp']).to_numpy() if {'Sim', 'Exp'} <= set(local_df.columns) else np.zeros(len(local_df), bool)
    for par in mapped:
        dw[par] = transform_column(local_df[par], ptypes[par], sim_lt_exp, local_SL_cutoff)
    dx = dw.copy()     # normalized continuous coordinates (dw gets overwritten with bin indices on the grid path)

    medoid_forced_ids = None

    if seg_strategy == "Direct R-Score Maximization" and direct_max_indices is not None:
        dcode = pd.Series(range(len(local_df)), index=local_df.index).astype(str)
    elif seg_strategy == "K-Medoids Proximity":
        if stratified_kmedoids and len(discrete) > 0:
            # --- STRATIFIED K-MEDOIDS: cluster independently inside each discrete stratum ---
            dcode = pd.Series(index=local_df.index, dtype=object)
            medoid_forced_ids_list = []
            for strata_key, group_indices in local_df.groupby(discrete).groups.items():
                stratum_df = local_df.loc[group_indices]
                coords_raw = dx.loc[group_indices, mapped].to_numpy() if len(mapped) > 0 else np.zeros((len(stratum_df), 1))
                coords = _maybe_pca(coords_raw, use_pca, pca_components)

                stratum_k = max(1, int(round(kmedoids_k * (len(stratum_df) / len(local_df)))))
                actual_k = min(stratum_k, len(coords))
                prefix = "_".join(map(str, strata_key)) if isinstance(strata_key, tuple) else str(strata_key)

                if actual_k < 2:
                    dcode.loc[group_indices] = f"{prefix}_0"
                    if plain_medoids:
                        medoid_forced_ids_list.append(stratum_df.iloc[0]['ID'])
                else:
                    assignments, medoid_pos = _cluster_medoids(coords, actual_k, kmedoids_engine)
                    if plain_medoids:
                        medoid_forced_ids_list.extend(stratum_df.iloc[medoid_pos]['ID'].tolist())
                    dcode.loc[group_indices] = [f"{prefix}_{c}" for c in assignments]
            if plain_medoids:
                medoid_forced_ids = medoid_forced_ids_list
        else:
            # --- REGULAR K-MEDOIDS (discrete parameters one-hot encoded) ---
            cont = dx[mapped].to_numpy() if len(mapped) > 0 else np.zeros((len(local_df), 1))
            if len(discrete) > 0:
                one_hot = _onehot(local_df, discrete, onehot_distance).to_numpy()
                if pca_continuous_only:
                    # PCA on the continuous block only; otherwise the 0/1 columns dominate the
                    # variance and PCA discards T, p, phi ... in favour of the category axes.
                    coords = np.hstack([_maybe_pca(cont, use_pca, pca_components), one_hot])
                else:
                    coords = _maybe_pca(np.hstack([cont, one_hot]), use_pca, pca_components)
            else:
                coords = _maybe_pca(cont, use_pca, pca_components)

            actual_k = min(kmedoids_k, len(coords))
            if actual_k < 2:
                dcode = pd.Series("0", index=local_df.index)
            else:
                assignments, medoid_pos = _cluster_medoids(coords, actual_k, kmedoids_engine)
                if plain_medoids:
                    medoid_forced_ids = local_df.iloc[medoid_pos]['ID'].tolist()
                dcode = pd.Series(assignments, index=local_df.index).astype(str)
    else:
        # --- STANDARD GRID ---
        for par in mapped:
            if plog[par] == "abs":
                qlist = list(np.linspace(0, 1, pcells[par] + 1))
                qstor = pd.cut(dw[par], bins=qlist, labels=range(0, pcells[par]), include_lowest=True)
            elif plog[par] == "rank":
                qstor = equal_frequency_binning(dw[par], pcells[par])
            elif plog[par] == "sum":
                qstor = equal_sum_bins_simple(dw[par], pcells[par])
            elif plog[par] == "csqsum":
                qstor = equal_sum_bins_simple(dw[par] * dw[par] * local_df_corr, pcells[par])
            binned[par] = [int(w) for w in qstor]
            dw[par] = binned[par]
        # Cell code: discrete values from the raw data, bin indices for continuous ones.
        # A separator is required, otherwise bins (1, 12) and (11, 2) would collide.
        parts = [(dw[c] if c in mapped else local_df[c]).astype(str) for c in local_fullp]
        dcode = pd.concat(parts, axis=1).agg('|'.join, axis=1) if parts else pd.Series("0", index=local_df.index)

    dp = pd.DataFrame({
        'ID': local_df['ID'], 'Type': local_df['Type'], 'Path': local_df['Path'],
        'Xmlid': local_df['Xmlid'], 'Point': local_df['Point'], 'CODE': dcode,
        'ERRF': local_df['ErrF'], 'ExE': local_df['ExE'], 'Force': local_df['Force']
    })

    dp['WT'] = 1.0 / (dp['Xmlid'].map(dpX) * dp['Type'].map(dpTX))
    dp['CERSC'] = dp['ERRF'] * dp['WT']

    dpE = dp.groupby('CODE')['CERSC'].sum()

    if seg_strategy == "Direct R-Score Maximization" and direct_max_indices is not None:
        dpSELECT = dp[dp['ID'].isin(direct_max_indices)].copy()
        dpSELECT['CODE_WEIGHT'] = 1.0
    elif seg_strategy == "K-Medoids Proximity" and plain_medoids and medoid_forced_ids is not None:
        dpSELECT = dp[dp['ID'].isin(medoid_forced_ids)].copy()
        dpSELECT['CODE_WEIGHT'] = 1.0
    else:
        dp['SNEED'] = local_df[local_sorter]
        if local_sortrule == 'all_three':
            dpSELECT = _all_three_selection(dp)
        else:
            grp = dp.groupby('CODE', dropna=False)['SNEED']
            if local_sortrule == 'min':
                dpS = grp.min()
            elif local_sortrule == 'max':
                dpS = grp.max()
            elif local_sortrule == 'mean':
                dpS = grp.mean()
            elif local_sortrule == 'middle':
                dpS = (grp.max() - grp.min()) / 2.0 + grp.min()
            else:  # median
                dpS = grp.median()
            dist = (dp['SNEED'] - dp['CODE'].map(dpS)).abs()
            dpSELECT = dp.loc[dist.groupby(dp['CODE']).idxmin()].copy()
            dpSELECT['CODE_WEIGHT'] = 1.0

    forced_mask = (dp['Force'] == 1) & (~dp['ID'].isin(dpSELECT['ID']))
    if forced_mask.any():
        forced_df = dp.loc[forced_mask].copy()
        forced_df['CODE_WEIGHT'] = 1.0
        dpSELECT = pd.concat([dpSELECT, forced_df])

    dpSELECT = dpSELECT.reset_index(drop=True)
    # Each cell's total corrected error is shared among its selected points so that the shares sum to 1.
    # (Same as the old "/ count" for single picks; also correct for all_three and forced points.)
    dpSELECT['CODE_WEIGHT'] = dpSELECT['CODE_WEIGHT'] / dpSELECT.groupby('CODE')['CODE_WEIGHT'].transform('sum')
    dpSELECT['CERS'] = dpSELECT['CODE'].map(dpE) * dpSELECT['CODE_WEIGHT']

    dpX2 = dpSELECT.groupby('Xmlid').size()
    dpTX2 = dpSELECT.filter(['Type', 'Xmlid']).drop_duplicates().groupby('Type')['Xmlid'].size()

    sel_ids = dpSELECT['ID'].to_numpy()
    pbase = dx[mapped].to_numpy() if len(mapped) > 0 else np.zeros((len(dx), 1))
    pred = dx.loc[sel_ids, mapped].to_numpy() if len(mapped) > 0 else np.zeros((len(dpSELECT), 1))
    Emax = _hull_loss(pbase, pred)

    dpX2_mapped = dpSELECT['Xmlid'].map(dpX2).fillna(1).to_numpy()
    dpTX2_mapped = dpSELECT['Type'].map(dpTX2).fillna(1).to_numpy()

    EF_arr = dpSELECT['ERRF'].to_numpy()
    CERS_arr = dpSELECT['CERS'].to_numpy()

    weightlist = (CERS_arr * dpTX2_mapped * dpX2_mapped) / np.where(EF_arr == 0, 1.0, EF_arr)
    wsumlist = CERS_arr.tolist()
    correct = (1.0 / (dpTX2_mapped * dpX2_mapped)).tolist()

    xmllist = dpSELECT['Xmlid'].tolist()
    pointlist = dpSELECT['Point'].tolist()
    paths = dpSELECT['Path'].tolist()
    types_ = dpSELECT['Type'].tolist()
    devices = local_df['Device'].reindex(sel_ids).tolist() if 'Device' in local_df.columns else [None] * len(sel_ids)

    sigmaset, nameset = [], []
    for xml, point_val, path_val, row_type, dev_val, nid_val in zip(xmllist, pointlist, paths, types_, devices, weightlist):
        if row_type == 'concentration':
            sigmaset.append(f"{xml} {dev_val} {point_val} {nid_val:.3g}")
            nameset.append(f"NAME {path_val}{xml}.xml POINTS {point_val} INCLUDE_SPECIES {dev_val}")
        else:
            sigmaset.append(f"{xml} - {point_val} {nid_val:.3g}")
            nameset.append(f"NAME {path_val}{xml}.xml POINTS {point_val}")

    weightlist = weightlist.tolist()
    checked = weightlist if e_check == "Weight" else wsumlist

    H = entropy(checked) if len(checked) > 0 else 0.0
    H_normalized = H / np.log(len(checked)) if len(checked) > 1 else 0.0
    effective_k = int(np.exp(H)) if len(checked) > 0 else 0
    utilization = effective_k / len(checked) if len(checked) > 0 else 0.0

    dpSELECT['NW'] = weightlist
    dpSELECT['WTc'] = correct

    try:
        if len(discrete) > 0 and not stratified_kmedoids and seg_strategy in ["K-Medoids Proximity", "Direct R-Score Maximization"]:
            one_hot_full = _onehot(local_df, discrete, onehot_distance)
            full_feature_space = pd.concat([dx[mapped], one_hot_full], axis=1) if len(mapped) > 0 else one_hot_full
            coords_all = full_feature_space.to_numpy(dtype=float)
            coords_sel = full_feature_space.loc[sel_ids].to_numpy(dtype=float)
        else:
            coords_all = pbase.astype(float)
            coords_sel = pred.astype(float)

        dist_matrix = cdist(coords_all, coords_sel, metric='euclidean')
        min_distances = np.min(dist_matrix, axis=1)

        error_weights = dp['CERSC'].to_numpy()
        total_err = np.sum(error_weights)
        if total_err > 0:
            predictive_rmsd = np.sqrt(np.sum((error_weights / total_err) * (min_distances ** 2)))
        else:
            predictive_rmsd = np.sqrt(np.mean(min_distances ** 2))

        true_errors = dp['ERRF'].to_numpy()
        predicted_errors = dpSELECT['ERRF'].to_numpy()[np.argmin(dist_matrix, axis=1)]
        denom_err = np.std(true_errors) if np.std(true_errors) > 0 else 1.0

        if rrmse_method == "Clusters Average":
            cl = pd.DataFrame({'c': dp['CODE'].to_numpy(), 't': true_errors, 'p': predicted_errors}).groupby('c').mean()
            cluster_residuals = (cl['t'] - cl['p']).to_numpy()
            reconstruction_rmse = np.sqrt(np.mean(cluster_residuals ** 2)) / denom_err
        else:
            reconstruction_rmse = np.sqrt(np.mean((true_errors - predicted_errors) ** 2)) / denom_err

        weights_all_norm = error_weights / total_err if total_err > 0 else np.ones(len(dp)) / len(dp)
        sel_weights_raw = dpSELECT['CERS'].to_numpy()
        total_sel_w = np.sum(sel_weights_raw)
        weights_sel_norm = sel_weights_raw / total_sel_w if total_sel_w > 0 else np.ones(len(dpSELECT)) / len(dpSELECT)

        E_xy = weights_all_norm @ dist_matrix @ weights_sel_norm
        E_yy = weights_sel_norm @ cdist(coords_sel, coords_sel) @ weights_sel_norm
        E_xx = cached_exx(coords_all, weights_all_norm)

        energy_dist = 2 * E_xy - E_xx - E_yy
        energy_fitness = np.exp(-1.0 * energy_dist)

    except Exception:
        predictive_rmsd = 1.0
        reconstruction_rmse = 1.0
        energy_fitness = 0.0

    if fitness_method == "Energy Distance Decay":
        final_computed_score = energy_fitness
    elif fitness_method == "EW-RMSD (Inverse)":
        final_computed_score = 1.0 / (1.0 + predictive_rmsd)
    elif fitness_method == "R-RMSE (Inverse)":
        final_computed_score = 1.0 / (1.0 + reconstruction_rmse)
    else:
        beta1, beta2, beta3 = 2.0, 1.0, 1.5
        norm_ratio = (predictive_rmsd / D_max) if D_max > 0 else predictive_rmsd
        final_computed_score = utilization * np.exp(-1.0 * (beta1 * Emax + beta2 * (norm_ratio ** 2) + beta3 * reconstruction_rmse))

    return (dp, dw, dx, dpSELECT, sigmaset, nameset, xmllist, pointlist, weightlist, Emax, H_normalized, effective_k, utilization, predictive_rmsd, reconstruction_rmse, energy_fitness, final_computed_score)


# --- DIRECT PARAMETER OPTIMIZATION ENGINE ---
def run_direct_r_score_optimization(mapped, discrete, ptypes, plog, e_check, df, fullp, sorter, sortrule, SL_cutoff, target_k, D_max, fitness_method="Energy Distance Decay", max_iterations=200, use_pca=False, pca_components=2, rrmse_method="Points Average", seed=42):
    rng = random.Random(seed)   # reproducible: same settings -> same selection
    all_available_ids = df['ID'].tolist()
    current_selection_ids = rng.sample(all_available_ids, min(target_k, len(all_available_ids)))

    def evaluate_subset_fitness(candidate_ids):
        res = run_discretization_core(
            mapped, discrete, ptypes, {}, plog, e_check, df, fullp, sorter, sortrule, SL_cutoff,
            seg_strategy="Direct R-Score Maximization", direct_max_indices=candidate_ids,
            fitness_method=fitness_method, D_max=D_max, use_pca=use_pca, pca_components=pca_components,
            rrmse_method=rrmse_method
        )
        return res[16]

    current_fitness = evaluate_subset_fitness(current_selection_ids)

    for _ in range(max_iterations):
        candidate_selection = current_selection_ids.copy()
        candidate_selection.remove(rng.choice(candidate_selection))
        selected = set(candidate_selection)
        unselected_pool = [i for i in all_available_ids if i not in selected]
        if not unselected_pool:
            break
        candidate_selection.append(rng.choice(unselected_pool))

        candidate_fitness = evaluate_subset_fitness(candidate_selection)
        if candidate_fitness > current_fitness:
            current_selection_ids = candidate_selection
            current_fitness = candidate_fitness

    return current_selection_ids


@st.cache_data(show_spinner="Optimizing selection directly...")
def cached_direct_optimization(*args, **kwargs):
    """Cached so the 300-iteration search is not re-run on every widget interaction."""
    return run_direct_r_score_optimization(*args, **kwargs)


# --- PARALLEL SWEEP WORKER ---
# All inputs arrive through `ctx` (pickled to each worker). No module-level globals are
# relied upon, so this works no matter how joblib/loky imports the module.
def eval_variation_worker(var, ctx):
    common = dict(fitness_method=ctx['fitness_method'], D_max=ctx['D_max'], use_pca=ctx['use_pca'],
                  pca_components=ctx['pca_components'], rrmse_method=ctx['rrmse_method'])
    base = (ctx['mapped'], ctx['discrete'], ctx['ptypes'])
    tail = (ctx['e_check'], ctx['df'], ctx['fullp'], ctx['sorter'], ctx['sortrule'], ctx['SL_cutoff'])

    if ctx['seg_strategy'] == "Direct R-Score Maximization":
        optimized_ids = run_direct_r_score_optimization(
            *base, ctx['plog'], *tail, target_k=var[0], max_iterations=100, seed=var[0], **common)
        S_res = run_discretization_core(
            *base, {}, ctx['plog'], *tail, seg_strategy="Direct R-Score Maximization",
            direct_max_indices=optimized_ids, **common)
    elif ctx['seg_strategy'] == "K-Medoids Proximity":
        S_res = run_discretization_core(
            *base, {}, ctx['plog'], *tail, seg_strategy="K-Medoids Proximity", kmedoids_k=var[0],
            plain_medoids=ctx['plain_medoids'], stratified_kmedoids=ctx['stratified_kmedoids'],
            kmedoids_engine=ctx['kmedoids_engine'], onehot_distance=ctx['onehot_distance'],
            pca_continuous_only=ctx['pca_continuous_only'], **common)
    else:
        cset_cells = {par: var[p] for p, par in enumerate(ctx['mapped'])}
        S_res = run_discretization_core(
            *base, cset_cells, ctx['plog'], *tail, seg_strategy="Standard Grid", **common)

    SdpSELECT, rvalue = S_res[3], S_res[16]
    return var, rvalue, len(SdpSELECT), selection_weight_vector(ctx['dp_ids'], SdpSELECT)


def score_level(score: float, levels):
    """Highest level (levels sorted descending) with score >= level%. None if below all."""
    pct = score * 100.0
    for lvl in levels:
        if pct >= lvl:
            return lvl
    return None


# --- STREAMLIT UI CONTENT ENGINE ---
def main():
    version = "2.03-OneHotControl"
    st.set_page_config(page_title=f"Datared_v{version}", layout="wide")
    st.title(f"RAPOD Parallel Data Reductor v{version}")

    col1, col2 = st.columns(2)
    uploaded_file = col1.file_uploader("Experimental data:", type="csv")
    uploaded_res = col2.file_uploader("Optimization results (optional):", type="csv")

    with st.sidebar:
        st.header("Segmentation Control")
        seg_strategy = st.selectbox("Strategy Engine:", ["Standard Grid", "K-Medoids Proximity", "Direct R-Score Maximization"])

        fitness_method = st.selectbox(
            "Primary Fitness Engine:",
            ["Energy Distance Decay", "Unified R-Score (Legacy)", "EW-RMSD (Inverse)", "R-RMSE (Inverse)"],
            help="Selects the evaluation objective framework used for scanning, ranking, and direct optimization routines."
        )

        rrmse_method = st.radio(
            "R-RMSE Computation Method:",
            ["Points Average", "Clusters Average"],
            help="Choose whether to evaluate reconstruction errors over individual datapoints or aggregated cluster averages."
        )

        st.markdown("---")
        use_pca = st.toggle("Enable PCA Transformation", value=False, help="Applies Principal Component Analysis feature reduction prior to clustering operations.")
        if use_pca:
            pca_mode = st.radio("PCA Engine Mode:", ["Fixed Component Count", "Variance Limit"], help="Select whether to force a discrete count of components or bound them dynamically by cumulative explained variance.")
            if pca_mode == "Fixed Component Count":
                pca_components = int(st.number_input("PCA Components:", min_value=1, max_value=20, value=2, step=1))
            else:
                pca_variance_pct = st.slider("Cumulative Explained Variance Target (%):", min_value=50, max_value=99, value=90, step=1, help="PCA will automatically select the number of components required to capture at least this percentage of total variance.")
                pca_components = float(pca_variance_pct / 100.0)
            pca_continuous_only = st.toggle(
                "PCA on continuous parameters only", value=True, key="pca_cont_only",
                help="Recommended. If off, one-hot discrete columns go through PCA too and usually dominate it.")
        else:
            pca_components = 2
            pca_continuous_only = True

        st.markdown("---")
        with st.expander("🛡️ Data Preprocessing Settings", expanded=False):
            enable_pruning = st.toggle("Enable Outlier Pruning", value=True, help="Eliminates extreme data points via IQR before extraction blocks compute. Rows with Force = 1 are always kept.")
            iqr_multiplier = st.slider(
                "IQR Threshold Multiplier",
                min_value=1.5, max_value=6.0, value=3.0, step=0.5,
                help="1.5 filters moderate outliers. 3.0+ captures severe/extreme anomalies."
            )
            prune_scope = st.radio(
                "Check outliers in:",
                ["Selected continuous parameters", "All numeric columns"],
                help="'All numeric columns' was the old behaviour; it also prunes on ErrF, Sim, Exp, Point, ... which can throw away the highest-error points."
            )
        st.markdown("---")

    # --- Optimization results (perturbation) file ---
    pertdat, perts = None, None
    if uploaded_res:
        pertdat = load_csv(uploaded_res.getvalue(), sep=";", index_col=0)
        try:
            perts = [float(c) for c in pertdat.columns]
        except ValueError:
            perts = list(range(len(pertdat.columns)))

    if not uploaded_file:
        st.info("Waiting for file...")
        if pertdat is not None:
            with st.expander("Perturbation data"):
                st.dataframe(pertdat)
        return

    raw_df = load_csv(uploaded_file.getvalue(), header=0, delimiter=";")
    missing = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing:
        st.error(f"The data file is missing required column(s): {', '.join(missing)}")
        st.stop()
    if (raw_df['Type'] == 'concentration').any() and 'Device' not in raw_df.columns:
        st.error("Rows with Type = 'concentration' need a 'Device' column.")
        st.stop()

    df = raw_df.copy()
    df['_row'] = np.arange(len(df))            # original row position, used to align the results file
    has_sim_exp = 'Sim' in df.columns and 'Exp' in df.columns
    if has_sim_exp:
        df['ErrSign'] = np.where(df['Sim'] >= df['Exp'], 'POS', 'NEG')

    selectable = [c for c in df.columns if c not in HELPER_COLUMNS]
    mapped, discrete = [], []

    with col1.expander("Select discrete parameters"):
        use_err_sign = st.checkbox("Include Error Sign (+/-) as discrete parameter", value=False, disabled=not has_sim_exp)
        if use_err_sign and has_sim_exp:
            discrete.append('ErrSign')
            st.info("Added 'ErrSign' as a discrete parameter based on (Sim - Exp).")
        for column in selectable:
            if st.checkbox(column, key=f"disc{column}"):
                discrete.append(column)

    with col2.expander("Select continuous parameters"):
        for column in selectable:
            if st.checkbox(column, key=f"cont{column}"):
                mapped.append(column)

    non_numeric = [c for c in mapped if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        st.error(f"Continuous parameters must be numeric: {', '.join(non_numeric)}")
        st.stop()

    # --- Outlier pruning (after parameter selection so it can target the chosen columns) ---
    if enable_pruning:
        if prune_scope == "Selected continuous parameters":
            prune_cols = mapped
        else:
            prune_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ("ID", "_row", "Force")]
        df, removed_points = prune_outliers(df, prune_cols, multiplier=iqr_multiplier)
        if not prune_cols:
            st.sidebar.caption("Outlier pruning: no columns to check yet.")
        elif removed_points > 0:
            st.sidebar.info(f"Pruned **{removed_points}** extreme outlier rows from dataset.")
        else:
            st.sidebar.success("Clean data profile: 0 outliers detected.")
    df = normalize_ids(df)

    n_rows = len(df.index)
    if n_rows < 3:
        st.error("At least 3 data rows are needed (after pruning).")
        st.stop()

    # Results file aligned to the rows that survived pruning
    pert_aligned = None
    if pertdat is not None:
        if len(pertdat) == len(raw_df):
            pert_aligned = pertdat.iloc[df['_row'].to_numpy()]
        else:
            st.warning(f"Optimization results have {len(pertdat)} rows but the data file has {len(raw_df)}; result plots are disabled.")

    dimensionality = len(mapped)
    D_max = np.sqrt(dimensionality) / 2.0 if dimensionality > 0 else 0.5

    with st.sidebar:
        default_k = max(2, n_rows // 2)
        if seg_strategy in ("Direct R-Score Maximization", "K-Medoids Proximity"):
            label = "Target Points (k):" if seg_strategy == "Direct R-Score Maximization" else "Target Clusters (k):"
            k_col1, k_col2 = st.columns([2, 1])
            k_slide = k_col1.slider(label, 2, n_rows, min(default_k, n_rows), key="k_slider")
            kmedoids_k = int(k_col2.number_input("Value:", 2, n_rows, value=k_slide, step=1, key="k_numeric"))
        else:
            kmedoids_k = 25

        plain_medoids = False
        stratified_kmedoids = False
        kmedoids_engine = ENGINE_KMEANS
        onehot_distance = OLD_MISMATCH_DISTANCE
        if seg_strategy == "K-Medoids Proximity":
            kmedoids_engine = st.selectbox(
                "Clustering engine:", KMEDOIDS_ENGINES, key="kmedoids_engine",
                help="KMeans + nearest point: KMeans centroids snapped to the closest real point (fast, approximate). "
                     "True K-Medoids: medoids are chosen directly to minimise the total distance of all points to "
                     "their medoid (FasterPAM swap search). Less sensitive to outliers, slower for large k.")
            plain_medoids = st.toggle("Plain Medoids (Bypass Sorting Rules)", value=False, key="plain_medoids_toggle")
            stratified_kmedoids = st.checkbox(
                "Stratified K-Medoids Clustering",
                value=False,
                disabled=(len(discrete) == 0),
                help="Executes K-Medoids independently across combinations of selected discrete parameters to preserve discrete distribution boundaries."
            )
            if len(discrete) == 0:
                st.caption("*(Select discrete parameters above to enable stratification)*")
            onehot_distance = OLD_MISMATCH_DISTANCE
            if len(discrete) > 0 and not stratified_kmedoids:
                st.caption("*(One-Hot Encoding active for regular K-Medoids)*")
                onehot_distance = st.slider(
                    "Discrete mismatch distance:", 0.0, 3.0, round(OLD_MISMATCH_DISTANCE, 2), 0.05, key="onehot_dist",
                    help="Distance added when two points differ in one discrete parameter. Each continuous parameter "
                         "spans 0-1. 0 = ignore discrete parameters (same as not selecting them); 1.41 = previous "
                         "behaviour; large values approach full stratification. Values around 0.3-1 let device/fuel "
                         "matter without overriding T, p, phi.")

            # --- STRATIFICATION ADVISOR & INFORMATION PRESERVATION WIDGET ---
            with st.expander("📊 Stratification Advisor & Preserved Info", expanded=True):
                if len(discrete) == 0:
                    st.info("💡 **Regular Preferred**: No discrete parameters selected.")
                else:
                    strata_groups = df.groupby(discrete)
                    num_strata = strata_groups.ngroups
                    min_strata_size = strata_groups.size().min()

                    if num_strata > 1 and kmedoids_k >= num_strata and min_strata_size >= 2:
                        st.success(f"🎯 **Stratified Preferred**: Dataset contains **{num_strata}** distinct strata with sufficient points.")
                    elif kmedoids_k < num_strata:
                        st.warning(f"⚠️ **Regular Preferred**: Target clusters ($k={kmedoids_k}$) is smaller than total strata count ({num_strata}).")
                    else:
                        st.info(f"💡 **Regular Preferred**: Strata imbalance detected (min stratum size = {min_strata_size}).")

                    # Expensive (an extra KMeans), so only on request
                    if not stratified_kmedoids and st.toggle("Compute preservation metrics", value=False, key="adv_metrics"):
                        st.caption("**Strata Information Preservation (Regular One-Hot Mode)**")
                        one_hot_eval = _onehot(df, discrete, onehot_distance)
                        if len(mapped) > 0:
                            # min-max scale so continuous columns are comparable to the 0/1 one-hot columns
                            num = df[mapped].astype(float)
                            rng_ = (num.max() - num.min()).replace(0, 1.0)
                            combined_eval = pd.concat([(num - num.min()) / rng_, one_hot_eval], axis=1)
                        else:
                            combined_eval = one_hot_eval
                        coords_raw = combined_eval.to_numpy()
                        actual_k = min(kmedoids_k, len(coords_raw))

                        if actual_k >= 2:
                            eval_labels, selected_medoid_indices = _cluster_medoids(coords_raw, actual_k, kmedoids_engine)
                            df_eval = df.copy()
                            df_eval['cluster'] = eval_labels

                            original_entropy = entropy(strata_groups.size())
                            cluster_strata_counts = df_eval.groupby(['cluster'] + discrete).size().unstack(fill_value=0)
                            cluster_entropies = cluster_strata_counts.apply(entropy, axis=1)
                            weighted_cluster_entropy = (df_eval.groupby('cluster').size() / len(df_eval) * cluster_entropies).sum()
                            entropy_retention = max(0.0, (1.0 - (weighted_cluster_entropy / original_entropy)) * 100) if original_entropy > 0 else 100.0

                            medoid_strata_count = df_eval.iloc[selected_medoid_indices].groupby(discrete).ngroups
                            strata_coverage = (medoid_strata_count / num_strata) * 100

                            total_var = np.var(coords_raw, axis=0).sum()
                            if total_var > 0:
                                overall_mean = combined_eval.mean()
                                between_var = sum(len(group) * np.sum((combined_eval.loc[group.index].mean() - overall_mean) ** 2) for _, group in strata_groups) / len(df)
                                strata_var_ratio = (between_var / total_var) * 100
                            else:
                                strata_var_ratio = 100.0

                            st.metric("Strata Coverage Ratio", f"{strata_coverage:.1f}%", help="Percentage of distinct discrete strata represented in the selected medoids.")
                            st.metric("Discrete Entropy Retention", f"{entropy_retention:.1f}%", help="Higher percentage indicates clusters successfully separate discrete categories.")
                            st.metric("Between-Strata Variance", f"{strata_var_ratio:.1f}%", help="Proportion of overall feature variance explained by the discrete groupings.")

        st.markdown("---")
        e_check = st.selectbox("Entropy base:", ["Weight", "Cell_error"])
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in HELPER_COLUMNS]
        sorter = st.selectbox("Selection parameter:", numeric_cols, index=numeric_cols.index('ErrF') if 'ErrF' in numeric_cols else 0)
        sortrule = st.selectbox("Selection parameter rule:", ["median", "max", "min", "mean", "middle", "all_three"])

    if len(mapped) == 0 and len(discrete) == 0:
        return

    fullp = discrete + mapped
    types = ["lin", "rec", "log", "signlog", "symsignlog"] if has_sim_exp else ["lin", "rec", "log"]
    logics = ["abs", "rank", "sum", "csqsum"]
    pcells, ptypes, plog = {}, {}, {}

    st.markdown("---")
    SL_cutoff = 0
    with st.sidebar:
        st.markdown("---")
        with st.expander("Parameter transformation"):
            for param in mapped:
                ptypes[param] = st.selectbox(f"{param}", types, key=f"ptype_{param}")

        if seg_strategy == "Standard Grid":
            st.markdown("---")
            with st.expander("Parameter cells"):
                for p in mapped:
                    pcells[p] = st.slider(f"{p}", 1, 10, 3, key=f"pcell_{p}")
            st.markdown("---")
            with st.expander("Selection logic"):
                for p in mapped:
                    plog[p] = st.selectbox(f"{p}", logics, key=f"plog_{p}")
        else:
            for p in mapped:
                pcells[p] = 3
                plog[p] = "abs"

    if seg_strategy == "Direct R-Score Maximization":
        optimized_display_ids = cached_direct_optimization(
            mapped, discrete, ptypes, plog, e_check, df, fullp, sorter, sortrule, SL_cutoff,
            target_k=kmedoids_k, D_max=D_max, fitness_method=fitness_method, max_iterations=300,
            use_pca=use_pca, pca_components=pca_components, rrmse_method=rrmse_method
        )
    else:
        optimized_display_ids = None

    dp, dw, dx, dpSELECT, sigmaset, nameset, xmllist, pointlist, weightlist, Emax, H_normalized, effective_k, utilization, predictive_rmsd, reconstruction_rmse, energy_fitness, active_score = run_discretization_core(
        mapped, discrete, ptypes, pcells, plog, e_check, df, fullp, sorter, sortrule, SL_cutoff,
        seg_strategy=seg_strategy, kmedoids_k=kmedoids_k, plain_medoids=plain_medoids, direct_max_indices=optimized_display_ids,
        fitness_method=fitness_method, D_max=D_max, use_pca=use_pca, pca_components=pca_components, rrmse_method=rrmse_method,
        stratified_kmedoids=stratified_kmedoids, kmedoids_engine=kmedoids_engine,
        onehot_distance=onehot_distance, pca_continuous_only=pca_continuous_only
    )

    n_sel = len(dpSELECT)
    col1, col2 = st.columns(2)
    col1.write(f"Number of representative points: **{n_sel} / {len(dp)}**")
    col2.write(f"Convex hull volume alignment: **{(1 - Emax) * 100:.2f}%**")
    col1.write(f"Normalized entropy of the reduced set: {H_normalized * 100:.2f}%  -> **{effective_k} useful points ({effective_k / max(n_sel, 1) * 100:.2f}%)**")

    col2.write("**Target Evaluation Metrics Summary:**")
    col2.markdown(f"""
    * **Active Engine ({fitness_method}):** `{active_score:.4f}`
    * **Energy Distance Decay Metric:** `{energy_fitness:.4f}`
    * **EW-RMSD (Spatial Deviation):** `{predictive_rmsd:.4f}`
    * **R-RMSE (Manifold Reconstruction Error - {rrmse_method}):** `{reconstruction_rmse:.4f}`
    """)

    if len(discrete) > 0 and seg_strategy != "Standard Grid":
        with st.expander("Discrete strata diagnostics"):
            st.caption("How the reduced set covers each combination of discrete parameters. Large gaps between "
                       "'Error share' and 'Selected weight share', strata without representatives, or clusters "
                       "spanning several strata are the usual reasons a reduction drifts on validation.")
            key_all = df[discrete].astype(str).agg(" / ".join, axis=1)
            sel_ids = dpSELECT['ID'].to_numpy()
            sel_w = pd.Series(selection_weight_vector(dp['ID'].to_numpy(), dpSELECT), index=dp.index)
            diag = pd.DataFrame({
                "Points": key_all.value_counts(),
                "Selected": key_all.loc[sel_ids].value_counts(),
                "Error share %": dp['CERSC'].groupby(key_all).sum() / dp['CERSC'].sum() * 100,
                "Data weight share %": dp['WT'].groupby(key_all).sum() / dp['WT'].sum() * 100,
                "Selected weight share %": sel_w.groupby(key_all).sum() / max(sel_w.sum(), 1e-300) * 100,
            }).fillna(0)
            diag["Selected"] = diag["Selected"].astype(int)
            st.dataframe(diag.round(2).sort_values("Points", ascending=False))
            spans = dp.groupby('CODE').apply(lambda g: key_all.loc[g.index].nunique())
            n_mixed = int((spans > 1).sum())
            st.write(f"Clusters spanning more than one stratum: **{n_mixed} / {len(spans)}**  ·  "
                     f"strata without a representative: **{int((diag['Selected'] == 0).sum())} / {len(diag)}**")

    with st.expander("Visualizations:"):
        if len(mapped) >= 2:
            vcol1, vcol2 = st.columns(2)
            a = vcol1.selectbox("1. Parameter:", mapped, index=0, key="viz_a")
            b = vcol2.selectbox("2. Parameter:", mapped, index=1, key="viz_b")   # different default: KDE fails when a == b

            try:
                mapstyle = 'plasma'
                mrg = 0.05
                fc = [0, 0, 0, 0]
                upper = plt.cm.plasma(np.arange(254))
                cmap = mpl.colors.ListedColormap(np.vstack((fc, upper)), name='myColorMap')

                sc2 = ptypes[a]
                sc1 = ptypes[b]
                sel_ids = dpSELECT['ID'].to_numpy()

                if seg_strategy == "Standard Grid":
                    dim_a = int(dw[a].max() + 1)
                    dim_b = int(dw[b].max() + 1)
                    m2d = np.zeros([dim_a, dim_b])
                    e2d = np.zeros([dim_a, dim_b])
                    w2d = np.zeros([dim_a, dim_b])
                    n2d = np.zeros([dim_a, dim_b])
                    ia, ib = dw[a].to_numpy(dtype=int), dw[b].to_numpy(dtype=int)
                    sa, sb = dw[a].loc[sel_ids].to_numpy(dtype=int), dw[b].loc[sel_ids].to_numpy(dtype=int)
                    np.add.at(m2d, (ia, ib), 1)
                    np.add.at(e2d, (ia, ib), dp['CERSC'].to_numpy())
                    np.add.at(w2d, (sa, sb), dpSELECT['NW'].to_numpy())
                    np.add.at(n2d, (sa, sb), 1)
                    m2d, e2d, w2d, n2d = (np.flip(m, axis=0) for m in (m2d, e2d, w2d, n2d))

                g1, g2 = b, a
                fig = plt.figure(figsize=(16, 8))
                gs = GridSpec(2, 4, figure=fig)
                ax = fig.add_subplot(gs[0])

                x, y = dx[g1].to_numpy(), dx[g2].to_numpy()
                try:
                    xy = np.vstack([x, y])
                    z = gaussian_kde(xy)(xy)
                except Exception:      # singular data (e.g. a constant or duplicated column)
                    z = np.ones_like(x)
                idx = z.argsort()
                ax.scatter(x[idx], y[idx], c=z[idx], s=20, cmap=mapstyle, marker='s')

                ax.set_facecolor("black")
                ax.set_title("2D point density heatmap", color="gray")
                ax.set_xlabel(f"{g1} [{sc1} transformed]")
                ax.set_ylabel(f"{g2} [{sc2} transformed]")
                ax.margins(mrg)

                if seg_strategy == "Standard Grid":
                    def _heat(axis, data, fmt, title):
                        sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, norm=mpl.colors.PowerNorm(gamma=0.9, vmin=0, vmax=max(data.max(), 1e-12)), linewidths=0, ax=axis, cbar=False)
                        axis.set_title(title, color="gray")
                    _heat(fig.add_subplot(gs[1]), m2d, ".0f", "2D ORIGINAL POINTS")
                    _heat(fig.add_subplot(gs[2]), e2d, ".3f", "2D sum of CORRECTED ERRORS")
                    _heat(fig.add_subplot(gs[3]), w2d, ".2f", "2D sum of WEIGHTS")
                    _heat(fig.add_subplot(gs[5]), n2d, ".0f", "2D SELECTED POINTS")

                axF = fig.add_subplot(gs[4] if seg_strategy == "Standard Grid" else gs[1])
                axF.set_facecolor(fc)
                axF.set_xlabel(f"{g1} [{sc1} transformed]")
                axF.set_ylabel(f"{g2} [{sc2} transformed]")
                axF.plot(x, y, marker='s', color='gray', fillstyle='full', label="points", lw=0.0, ms=4, alpha=1)

                ps1 = dx.loc[sel_ids, g1].to_numpy()
                ps2 = dx.loc[sel_ids, g2].to_numpy()
                axF.plot(ps1, ps2, marker='s', color='red', fillstyle='none', lw=0.0, label="selected points", ms=4)

                try:
                    pfull = np.column_stack((ps1, ps2))
                    phull = ConvexHull(pfull)
                    hull_points = pfull[phull.vertices]
                    hull_closed = np.vstack([hull_points, hull_points[0]])
                    axF.plot(hull_closed[:, 0], hull_closed[:, 1], color='red', lw=2, alpha=0.5, label="convex hull")
                except Exception:
                    pass
                axF.set_title("Selected representative datapoints", color="gray")
                axF.margins(mrg)
                axF.legend(loc="best", framealpha=0, labelcolor=[1, 1, 1, 0.5])

                if pert_aligned is not None:
                    axG = fig.add_subplot(gs[1, 2:] if seg_strategy == "Standard Grid" else gs[3])
                    ow = dp['WT'].to_numpy()       # = CERSC / ERRF, but also defined when ERRF == 0
                    selCor = selection_weight_vector(dp['ID'].to_numpy(), dpSELECT)
                    torig = pert_aligned.mul(ow, axis=0).sum().tolist()
                    tnew = pert_aligned.mul(selCor, axis=0).sum().tolist()

                    axG.plot(perts, torig, lw=2.0, color="gray", label="Original data")
                    axG.plot(perts, tnew, lw=2.0, color="magenta", linestyle="--", label="Reduced data")
                    axG.legend(loc="best")
                    axG.set_xlabel("Optimization step")
                    axG.set_ylabel("Average error function.")

                fig.tight_layout()
                st.pyplot(fig, transparent=True)
                plt.close(fig)
            except Exception as e:
                plt.close('all')
                st.error("Error while generating visuals")
                st.exception(e)
        else:
            st.caption("Select at least two continuous parameters for the plots.")

    col1, col2 = st.columns(2)
    out_df = pd.DataFrame({"XML": xmllist, "POINT": pointlist, "WEIGHT": weightlist})

    with col1.expander("Output in OPTIMA++ input:"):
        lines = ["!----------------------------------------------", "!GENERATED WEIGHT BLOCK:", "POINT_WEIGHTS"]
        lines += sigmaset
        lines += ["END", "!----------------------------------------------", "!GENERATED NAME BLOCK:"]
        lines += nameset
        lines += ["!----------------------------------------------", "!GENERATED VALIDATION BLOCK:", "VALIDATE", "VALIDATE_INIT_SET on", "VALIDATE_ON_IMPROVEMENT"]
        lines += sorted(set("NAME " + df['Path'].astype(str) + df['Xmlid'].astype(str) + ".xml POINTS " + df['Point'].astype(str) + " WEIGHT 1.0"))
        lines += ["END", "END", "!----------------------------------------------"]
        endstr = "\n".join(lines)
        st.code(endstr)
        st.download_button("Download OPTIMA++ block", endstr, file_name="optima_weights.txt")

    with col2.expander("Output in table:"):
        st.dataframe(out_df.style.background_gradient(cmap=plt.colormaps.get_cmap('summer'), subset="WEIGHT"))

    st.markdown("---")
    st.header("Scanner")
    col1, col2 = st.columns(2)

    if seg_strategy in ["K-Medoids Proximity", "Direct R-Score Maximization"]:
        col1.write("Scans performance over explicit structural size bounds.")
        scan_col1, scan_col2 = col1.columns(2)
        k_start = scan_col1.number_input("Scan Count Min:", 2, n_rows, value=min(5, n_rows), step=1)
        k_end = scan_col2.number_input("Scan Count Max:", 2, n_rows, value=min(40, n_rows), step=1)
        variations = [(k,) for k in range(int(k_start), int(k_end) + 1)]
    else:
        col1.write("Scans parameter discretization performance for orthogonal cell resolution matrices.")
        prange = {p: col1.slider(f"{p}", 1, 12, (pcells[p], pcells[p]), key=f"scan_{p}") for p in mapped}
        candidates = [list(range(prange[p][0], prange[p][1] + 1)) for p in mapped]
        variations = list(itertools.product(*candidates))

    lvlstep = int(col2.number_input("Score value steps (%):", min_value=1, max_value=50, value=5, step=1, key="lvlstep"))
    levels = list(reversed(range(0, 100, lvlstep)))

    vlen = len(variations)
    if vlen > 2000:
        col2.warning(f"{vlen} combinations to evaluate — this may take a long time.")

    # Scan results belong to one specific data set + configuration. Drop them when that changes,
    # otherwise stale weight vectors (different length / meaning) get plotted against new data.
    scan_sig = repr((uploaded_file.name, uploaded_file.size, n_rows, mapped, discrete, sorted(ptypes.items()), sorted(plog.items()),
                     seg_strategy, fitness_method, rrmse_method, sorter, sortrule, e_check, use_pca, pca_components,
                     plain_medoids, stratified_kmedoids, kmedoids_engine, onehot_distance, pca_continuous_only, enable_pruning, iqr_multiplier, prune_scope))
    if st.session_state.get('scan_sig') not in (None, scan_sig):
        for k in ('grades', 'checkweights', 'scan_levels', 'scan_sig'):
            st.session_state.pop(k, None)
        col2.info("Settings changed since the last scan — previous scan results were cleared.")

    if col2.button("SCAN (Multi-Core Processing)", type="secondary", disabled=(vlen == 0)):
        grades = {lvl: {} for lvl in levels}
        weight_cols = {"ORIG": dp['WT'].to_numpy()}

        status_box = col2.empty()
        pbar = col2.empty()
        status_box.text("Assembling permutations and spinning up worker cores...")
        pbar.progress(0.0)

        ctx = dict(df=df, dp_ids=dp['ID'].to_numpy(), mapped=mapped, discrete=discrete, ptypes=ptypes, plog=plog,
                   e_check=e_check, fullp=fullp, sorter=sorter, sortrule=sortrule, SL_cutoff=SL_cutoff,
                   seg_strategy=seg_strategy, plain_medoids=plain_medoids, stratified_kmedoids=stratified_kmedoids,
                   kmedoids_engine=kmedoids_engine, onehot_distance=onehot_distance, pca_continuous_only=pca_continuous_only, fitness_method=fitness_method, D_max=D_max, use_pca=use_pca, pca_components=pca_components,
                   rrmse_method=rrmse_method)

        status_box.text(f"Processing calculations across cores... [0/{vlen}]")
        parallel_runner = Parallel(n_jobs=-1, backend="loky", return_as="generator")
        results_generator = parallel_runner(delayed(eval_variation_worker)(var, ctx) for var in variations)

        update_interval = max(1, vlen // 20)
        for idx, (var, scored_value, selected_points_len, selCor) in enumerate(results_generator):
            lvl = score_level(scored_value, levels)
            if lvl is not None:
                grades[lvl][str(var)] = selected_points_len
                weight_cols[f"{lvl}_{var}"] = selCor

            if (idx + 1) % update_interval == 0 or (idx + 1) == vlen:
                pbar.progress((idx + 1) / vlen)
                status_box.text(f"Processing calculations across cores... [{idx + 1}/{vlen}]")

        status_box.success(f"Successfully evaluated all {vlen} combinations using {fitness_method} objectives!")

        st.session_state.grades = {lvl: dict(sorted(g.items(), key=lambda item: item[1])) for lvl, g in grades.items()}
        st.session_state.checkweights = pd.DataFrame(weight_cols)
        st.session_state.scan_levels = levels
        st.session_state.scan_sig = scan_sig
        st.rerun()

    grades = st.session_state.get('grades')
    checkweights = st.session_state.get('checkweights')
    scan_levels = st.session_state.get('scan_levels', levels)   # the levels the scan was bucketed with

    if grades is not None:
        with col2.expander("Scan results:"):
            for lvl in scan_levels:
                if len(grades[lvl]) > 0:
                    st.write(f"Score over {lvl}% ({len(grades[lvl])}):")
                    st.dataframe(grades[lvl], height=160)

    if pert_aligned is not None and grades is not None and checkweights is not None:
        if col1.toggle("Plot fidelities"):
            st.subheader("Smooth Density Profiles by Discretization Quality")

            with st.form("fidelity_plot_form"):
                st.write("**Select quality bands to include:**")
                showing = {}
                cols_layout = st.columns(10, vertical_alignment="top")
                coln = 1
                showing['orig'] = cols_layout[0].checkbox("Original", value=st.session_state.get('showing_orig', True))
                for lvl in scan_levels:
                    if len(grades[lvl]) > 0:
                        showing[lvl] = cols_layout[coln].checkbox(f">{lvl}%", value=st.session_state.get(f'showing_{lvl}', True))
                        coln = 0 if coln == len(cols_layout) - 1 else coln + 1
                st.form_submit_button("Regenerate Plot", type="primary")

            st.session_state['showing_orig'] = showing['orig']
            for lvl in scan_levels:
                if len(grades[lvl]) > 0:
                    st.session_state[f'showing_{lvl}'] = showing[lvl]

            cmapl = plt.cm.jet
            categories = [("Original", "white", ["ORIG"], showing['orig'])]
            for l, lvl in enumerate(scan_levels):
                if len(grades[lvl]) > 0:
                    # prefix match: a plain substring test would put "95_(...)" into the "5" band etc.
                    cols = [c for c in checkweights.columns if c.startswith(f"{lvl}_")]
                    categories.append((f">{lvl}%", cmapl(l / len(scan_levels)), cols, showing[lvl]))

            active_categories = [cat for cat in categories if cat[3] and cat[2]]
            # Same (un-normalized) weighting as the plotted "Original" line, so the RMSD column is meaningful
            true_curve = pert_aligned.mul(checkweights["ORIG"].to_numpy(), axis=0).sum()

            if not active_categories:
                st.info("Please select at least one quality level and click 'Regenerate Plot'.")
            else:
                fig, ax = plt.subplots(figsize=(12, 7))
                summary_data = []
                x_numeric = np.arange(len(pert_aligned.columns))

                for label, color, cols, _ in reversed(active_categories):
                    weighted_series = [pert_aligned.mul(checkweights[c].to_numpy(), axis=0).sum()
                                       for c in cols if checkweights[c].sum() != 0]
                    if not weighted_series:
                        continue

                    df_cat = pd.concat(weighted_series, axis=1).T
                    y_mean = df_cat.mean(axis=0)
                    lw = 2.5 if label == "Original" else 1.5

                    if label != "Original":
                        base_alpha = max(0.005, min(0.04, 1.5 / len(cols)))
                        for p in np.linspace(0.01, 0.49, 40):
                            ax.fill_between(x_numeric, df_cat.quantile(p, axis=0), df_cat.quantile(1.0 - p, axis=0),
                                            color=color, alpha=base_alpha, interpolate=True)
                        ax.plot(x_numeric, df_cat.median(axis=0), color=color, linewidth=0.8, alpha=0.6, linestyle="-")
                        ax.plot(x_numeric, y_mean, color=color, linewidth=lw, linestyle="--", label=f"{label} (Mean Trend)")
                    else:
                        ax.plot(x_numeric, y_mean, color="black", linewidth=lw)
                        ax.plot(x_numeric, y_mean, color="white", linewidth=lw - 1, label=f"{label} (Original Reference)")

                    avg_range = (df_cat.max(axis=0) - df_cat.min(axis=0)).mean()
                    rmsd = np.sqrt(np.mean((y_mean - true_curve) ** 2))
                    summary_data.append({
                        "Quality Level": label,
                        "N variants": len(weighted_series),
                        "Mean Error": f"{y_mean.mean():.4f}",
                        "Mean's RMSD from original": f"{rmsd:.4f}",
                        "Max Envelope Width": f"{avg_range:.4f}"
                    })

                ax.set_xlabel("Perturbation Scenario", fontsize=12)
                ax.set_ylabel("Weighted Average Error", fontsize=12)
                ax.set_title("Continuous Density Distribution Across Quality Subsets", fontsize=13, pad=15)
                ax.set_xlim(-0.5, len(x_numeric) - 0.5)
                step = max(1, len(x_numeric) // 15)
                ax.set_xticks(x_numeric[::step])
                ax.set_xticklabels(pert_aligned.columns[::step], rotation=45, ha='right')
                ax.grid(True, alpha=0.15, linestyle='--')
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles, labels, bbox_to_anchor=(1.02, 1), ncol=1, fontsize="small", loc='upper left', frameon=False, labelcolor='white')

                plt.tight_layout()
                st.pyplot(fig, transparent=True)
                plt.close(fig)

                if summary_data:
                    st.write("**Summary Statistics**")
                    st.dataframe(pd.DataFrame(summary_data).set_index("Quality Level"), width='stretch')

    if pertdat is not None:
        with st.expander("Perturbation data"):
            st.dataframe(pertdat)
    if checkweights is not None:
        with st.expander("Scan weight data"):
            st.dataframe(checkweights)


if __name__ == '__main__':
    main()
