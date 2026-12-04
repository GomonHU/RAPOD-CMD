"""
datared_core - the point-selection engine of the RAPOD Parallel Data Reductor (Datared_gui),
without the Streamlit interface. Imported by datared_xml.py; Datared_gui can import it too.
Extracted unchanged from Datared_gui_vG7D.py (v2.03-OneHotControl).
"""
import random
from typing import Tuple
from warnings import simplefilter

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.stats import entropy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

REQUIRED_COLUMNS = ["Type", "Path", "Xmlid", "Point", "ErrF", "ExE", "Force"]
HELPER_COLUMNS = {"ErrSign", "_row"}          # internal columns, never offered as parameters


# --- PREPROCESSING ---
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
