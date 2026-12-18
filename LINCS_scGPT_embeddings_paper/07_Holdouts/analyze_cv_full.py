#!/usr/bin/env python
"""
Analysis of the full-LINCS cross-validations, limited to the tables that
02_Summary_across_holdouts_full.ipynb reads (main figure and supplementary sections).

One run = one fold of one hold-out, trained by Annotation_finetuning_2026_CV_full_paperFT.py
(--holdout profile|pert_id|scaffold|cell_line|dose --fold k), or the full-LINCS model with its own
train/validation split, the "No CV" reference (--holdout nocv). The fine-tuned embedding (scGPT_FT, obsm["X_scGPT"])
is compared with the level-3 expression of the same profiles (GEx, 978 landmark genes).

Tables:

| part       | table (fold run / nocv run)                                              | what                                                    |
|------------|---------------------------------------------------------------------------|---------------------------------------------------------|
| within     | representation_comparison.csv / _full.csv                                  | same-pert retrieval inside the held-out set (all profiles for nocv), hit/precision/MRR@k |
| cross      | same_pert_cross.csv / same_pert_train_val_crossset.csv                     | held-out query vs training reference, same pert_id (profile, cell line, dose; nocv: validation vs training) |
| moa_hit    | annotation_recovery_distinct.csv / _full.csv                               | MoA hit@k over distinct reference perturbations            |
| chem       | chemistry_recap.csv / _full.csv                                            | Tanimoto (Morgan r2, 2048 bits) recapitulation AUROC, closest 0.1% of pairs = positives |
| cc         | cc_recap.csv / _full.csv                                                   | Chemical Checker B1/B4/E1 (sign3) recapitulation AUROC, closest 0.1% = positives |
| projection | projection.npz (fold 0 of pert_id, scaffold, cell_line, dose)              | UMAP (t-SNE if UMAP is missing) of one profile per perturbation, training vs held-out (cell_line, dose: only perturbations profiled in both sets) |
| within_train  | representation_comparison_train.csv (fold runs only)                   | within-set retrieval inside the training set (split "train") |
| moa_hit_train | annotation_recovery_distinct_train.csv (fold runs only)                | MoA hit@k, training queries vs training reference, own pert_id excluded |
| gene       | gene_cell_decomposition_cross.csv / gene_cell_decomposition_full.csv       | target-gene AUROC of genetic perturbations (shRNA, CRISPR KO, overexpression): two different reagents against the same gene vs different-gene reagent pairs, one profile per reagent (10 draws), 10 negatives per positive, as panel F of 06_Baselines/05_all_baselines_figures.ipynb (profile, pert_id, cell_line, nocv) |
| pathway    | pathway_recovery.csv / pathway_recovery_full.csv                           | CORUM / Reactome / KEGG / GO recovery of genetic perturbations, same modality, hit / precision / MRR / Jaccard@k (pert_id, cell_line, nocv) |

Only scGPT_FT / GEx are computed, for the held-out arm (test_ood; test for profile) and, for the supplementary
training-arm panels, the training arm (*_train parts). The genetic tables (gene, pathway) are held-out arm only.
Per hold-out: scaffold and dose use trt_cp profiles only; for
profile, cell line and dose the query's own pert_id is excluded from the MoA tables (it is also in the training
set); same-compound pairs are dropped from the chemistry and CC cross-set pairs (a no-op for pert_id and scaffold
chemistry, where held-out and training compounds never share a pert_id; for CC it also drops InChIKey aliases split
between the folds of the pert_id hold-out).

topk_distinct_groups takes the first k distinct groups from the 2,048 nearest references, widens to the 32,768 nearest
for a query that does not reach k groups there and only then falls back to a full argsort (each pool is a prefix of
it); the MoA and pathway match/Jaccard matrices and the pathway support counts come from one
perturbation (gene) x perturbation (gene) table; cosine distances are float64 matrix products; pert_id comparisons use
integer codes.

Outputs: 07_Holdouts/Results/<CV_*_holdout_full>/fold_<k>/ or 07_Holdouts/Results/NoCV_full/. Finished tables are skipped
(--overwrite recomputes).
"""

import argparse
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------ paths
ROOT = Path("..")
OOD_DIR = ROOT / "07_Holdouts"
LEVEL3 = Path("../Data")

CV_DIRS = {"profile": "Profile/CV_profile_holdout_full",
           "pert_id": "Pert_id/CV_pert_holdout_full",
           "scaffold": "Scaffold/CV_scaffold_holdout_full",
           "cell_line": "Cell_line/CV_cellline_holdout_full",
           "dose": "Dose/CV_dose_holdout_full"}
RESULT_DIRS = {"profile": "CV_profile_holdout_full",
               "pert_id": "CV_pert_holdout_full",
               "scaffold": "CV_scaffold_holdout_full",
               "cell_line": "CV_cellline_holdout_full",
               "dose": "CV_dose_holdout_full",
               "nocv": "NoCV_full"}
TEST_SPLIT = {"profile": "test", "pert_id": "test_ood", "scaffold": "test_ood", "cell_line": "test_ood",
              "dose": "test_ood"}

COMPOUND_ONLY = ("scaffold", "dose")                  # 01_2 / 01_4: every split restricted to trt_cp
SAME_PERT_ACROSS = ("profile", "cell_line", "dose")   # a held-out pert_id can also be in the training set
PROJECTED = ("pert_id", "scaffold", "cell_line", "dose")
PROJECT_COMMON = ("cell_line", "dose")                  # projection restricted to perturbations in both sets

PARTS = ("within", "cross", "moa_hit", "chem", "cc", "projection",
         "within_train", "moa_hit_train", "gene", "pathway")
TRAIN_PARTS = ("within_train", "moa_hit_train")   # fold runs only
GENE_HOLDOUTS = ("profile", "pert_id", "cell_line")      # summary section on genetic perturbations (+ nocv)
PATHWAY_HOLDOUTS = ("pert_id", "cell_line")              # pathway rows of that section (+ nocv)
FOLD_FILES = {"within": "representation_comparison.csv",
              "cross": "same_pert_cross.csv",
              "moa_hit": "annotation_recovery_distinct.csv",
              "chem": "chemistry_recap.csv",
              "cc": "cc_recap.csv",
              "projection": "projection.npz",
              "within_train": "representation_comparison_train.csv",
              "moa_hit_train": "annotation_recovery_distinct_train.csv",
              "gene": "gene_cell_decomposition_cross.csv",
              "pathway": "pathway_recovery.csv"}
NOCV_FILES = {"within": "representation_comparison_full.csv",
              "cross": "same_pert_train_val_crossset.csv",
              "moa_hit": "annotation_recovery_distinct_full.csv",
              "chem": "chemistry_recap_full.csv",
              "cc": "cc_recap_full.csv",
              "gene": "gene_cell_decomposition_full.csv",
              "pathway": "pathway_recovery_full.csv"}

# ------------------------------------------------------------------ settings
REPRESENTATIONS = ["scGPT_FT", "GEx"]
K_VALUES = [1, 5, 10, 25, 50, 100]
TOPK = 100
ANN_K_DISTINCT = [1, 5, 10, 25, 50]
SEED = 0
TOP_PERCENT = 0.1          # a percentage: closest 0.1% of pairs are the positives
N_CHEM_SEEDS = 5
N_CC_SEEDS = 5
CC_SPACES = {"B1": "B/B1/B1.001", "B4": "B/B4/B4.001", "E1": "E/E1/E1.001"}
PROJ_SEED = 0
GENETIC_MODALITIES = ("trt_sh", "trt_xpr", "trt_oe")
PATHWAY_SOURCES = ("CORUM", "Reactome", "KEGG", "GO")    # order of the permutation seeds
PATHWAY_FILES = {"CORUM": "gene2corum.pkl", "Reactome": "gene2reactome.pkl", "KEGG": "gene2kegg.pkl"}
PATHWAY_K = [1, 5, 10, 25, 100]

CHUNK_BYTES = 2 * 1024 ** 3     # GPU memory for one block of query x reference similarities
DISTINCT_POOL = 2048            # nearest references searched first for distinct perturbations
DISTINCT_POOL2 = 32768          # second, larger pool before the full argsort

_T0 = time.time()


def log(msg):
    el = int(time.time() - _T0)
    print(f"[{el // 3600:02d}h{el % 3600 // 60:02d}m{el % 60:02d}s] {msg}", flush=True)


def write_csv(df, path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    log(f"wrote {path} ({len(df):,} rows)")


# ======================================================================================================== data
def _strings(values):
    return np.array([v.decode() if isinstance(v, bytes) else v for v in values], dtype=object)


def _obs_column(obs, name):
    """One obs column of an h5ad, read with h5py (anndata 0.7 and >= 0.8 layouts); missing categories -> None."""
    node = obs[name]
    if isinstance(node, h5py.Group):
        if "codes" not in node:
            return node["values"][:]
        cats, codes = _strings(node["categories"][:]), node["codes"][:]
    elif "categories" in node.attrs:
        cats, codes = _strings(obs.file[node.attrs["categories"]][:]), node[:]
    else:
        values = node[:]
        return _strings(values) if values.dtype.kind in "SO" else values
    out = cats[np.clip(codes, 0, None)]
    out[codes < 0] = None             # code -1 is a missing value, not the last category
    return out


def read_obs(path, columns=("pert_id", "pert_type", "cell_iname", "cmap_name")):
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        index = _obs_column(obs, obs.attrs["_index"]).astype(str)
        df = pd.DataFrame({c: _obs_column(obs, c) for c in columns})
    df.insert(0, "sample_id", index)
    return df


def read_embedding(path):
    with h5py.File(path, "r") as f:
        emb = np.ascontiguousarray(f["obsm"]["X_scGPT"][:], dtype=np.float32)
    obs = read_obs(path)
    if len(obs) != len(emb):
        raise ValueError(f"{path}: {len(emb)} embedding rows vs {len(obs)} obs rows")
    return emb, obs


class LincsGEx:
    """Level-3 expression of LINCS_2020_adata.h5ad (dense, float32), looked up by sample_id."""

    def __init__(self, path):
        self.path = Path(path)
        with h5py.File(self.path, "r") as f:
            obs = f["obs"]
            self.index = pd.Index(_obs_column(obs, obs.attrs["_index"]).astype(str))
            if isinstance(f["X"], h5py.Group):
                raise TypeError(f"{self.path}: sparse X is not supported")
        self.X = None

    def load(self):
        if self.X is None:
            log(f"reading GEx {self.path} ...")
            with h5py.File(self.path, "r") as f:
                self.X = f["X"][:]
            log(f"GEx {self.X.shape}")
        return self.X

    def take(self, sample_ids):
        pos = self.index.get_indexer(np.asarray(sample_ids, dtype=str))
        if (pos < 0).any():
            raise KeyError(f"{int((pos < 0).sum())} sample_ids not in {self.path}")
        return np.ascontiguousarray(self.load()[pos], dtype=np.float32)

    def release(self):
        self.X = None


def drop_zero_norm(reps, obs, label, step=200_000):
    """Profiles with an all-zero vector in any representation are removed from all of them (cosine undefined)."""
    bad = np.zeros(len(obs), dtype=bool)
    for name, mat in reps.items():
        for s in range(0, len(mat), step):
            blk = mat[s:s + step]
            if not np.isfinite(blk).all():
                raise ValueError(f"{label} {name}: non-finite values")
            bad[s:s + step] |= ~(blk != 0).any(axis=1)
    if bad.any():
        log(f"{label}: {int(bad.sum())} zero-norm profiles removed from every representation")
        reps = {name: mat[~bad] for name, mat in reps.items()}
        obs = obs.loc[~bad].reset_index(drop=True)
    return reps, obs, int(bad.sum())


def load_fold(args, gex):
    """Training and held-out sets of one fold: ({rep: matrix}, obs) per split, same profiles and order."""
    fold_dir = Path(args.cv_root) / CV_DIRS[args.holdout] / f"fold_{args.fold}"
    test_split = TEST_SPLIT[args.holdout]
    sets, info = {}, {}
    for split in ("train", test_split):
        path = fold_dir / f"embeddings_{split}_fold{args.fold}.h5ad"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: fold {args.fold} has not finished (training + embeddings)")
        emb, obs = read_embedding(path)
        if args.holdout in COMPOUND_ONLY:
            keep = (obs.pert_type.astype(str) == "trt_cp").to_numpy()
            emb, obs = emb[keep], obs.loc[keep].reset_index(drop=True)
        reps = {"scGPT_FT": emb, "GEx": gex.take(obs.sample_id.values)}
        reps, obs, n_zero = drop_zero_norm(reps, obs, split)
        sets[split] = (reps, obs)
        info[split] = {"n_profiles": len(obs), "n_perturbations": int(obs.pert_id.nunique()),
                       "n_zero_norm_removed": n_zero}
        log(f"{split}: {len(obs):,} profiles, {obs.pert_id.nunique():,} perturbations")
    gex.release()

    tr, te = sets["train"][1], sets[test_split][1]
    if set(tr.sample_id) & set(te.sample_id):
        raise AssertionError("training and held-out sets share profiles")
    if args.holdout in ("pert_id", "scaffold") and set(tr.pert_id) & set(te.pert_id):
        raise AssertionError("training and held-out sets share pert_id")
    return sets["train"], sets[test_split], test_split, info


def load_full_model(args, gex):
    """Full-LINCS model: all profiles, and its own 90/10 training/validation split (positional)."""
    emb, obs = read_embedding(args.ft_path)
    if not np.array_equal(obs.sample_id.values, gex.index.values):
        raise AssertionError(f"{args.ft_path} and {gex.path} do not list the same profiles in the same order")
    labels = np.asarray(pickle.load(open(Path(args.split_dir) / "sig_id_labels.pkl", "rb")))
    if not np.array_equal(labels, np.arange(len(obs))):
        raise AssertionError("sig_id codes differ from file positions: the saved split is not positional")
    train_idx = np.array(sorted(pickle.load(open(Path(args.split_dir) / "train_sig_id.pkl", "rb"))))
    val_idx = np.array(sorted(pickle.load(open(Path(args.split_dir) / "valid_sig_id.pkl", "rb"))))
    if set(train_idx.tolist()) & set(val_idx.tolist()):
        raise AssertionError("train/valid split overlaps")
    reps = {"scGPT_FT": emb, "GEx": np.ascontiguousarray(gex.load(), dtype=np.float32)}
    gex.X = None                          # the matrix now lives in reps only
    split = np.full(len(obs), "excluded", dtype=object)
    split[train_idx], split[val_idx] = "train", "val"
    reps, obs, n_zero = drop_zero_norm(reps, obs.assign(split=split), "all profiles")
    log(f"full-LINCS model: {len(obs):,} profiles ({(obs.split == 'train').sum():,} train, "
        f"{(obs.split == 'val').sum():,} validation), {obs.pert_id.nunique():,} perturbations")
    info = {"n_profiles": len(obs), "n_perturbations": int(obs.pert_id.nunique()), "n_zero_norm_removed": n_zero,
            "n_train": int((obs.split == "train").sum()), "n_val": int((obs.split == "val").sum())}
    return reps, obs, info


# ================================================================================================ retrieval
_DEVICE = None


def device():
    global _DEVICE
    import torch
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(f"top-k backend: torch {torch.__version__} on {_DEVICE}"
            + ("" if _DEVICE.type == "cuda" else "  (no GPU: this will be slow)"))
    return _DEVICE


def _unit_rows(x, step=200_000):
    """Rows scaled to unit length (float32), in blocks of rows to avoid full-size temporaries."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(x)
    for s in range(0, len(x), step):
        blk = x[s:s + step]
        out[s:s + step] = blk / np.linalg.norm(blk, axis=1, keepdims=True)
    return out


def _chunk(n_ref, cap):
    return int(max(16, min(cap, CHUNK_BYTES // (4 * max(n_ref, 1)))))


def _free_gpu():
    import torch
    if _DEVICE is not None and _DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def topk_cosine(query, reference, k=TOPK, same_set=False, query_groups=None, ref_groups=None):
    """Exact top-k cosine neighbours (torch path). Returns indices [n, k].
    With query_groups and ref_groups, every reference sharing the query's group is masked out."""
    import torch
    dev = device()
    r = _unit_rows(reference)
    q = r if same_set else _unit_rows(query)
    k = int(min(k, r.shape[0] - (1 if same_set else 0)))
    use_groups = query_groups is not None and ref_groups is not None
    if use_groups:
        rg, qg = np.asarray(ref_groups).astype(str), np.asarray(query_groups).astype(str)
        uniq, rg_code = np.unique(rg, return_inverse=True)
        pos = np.clip(np.searchsorted(uniq, qg), 0, len(uniq) - 1)
        qg_code = np.where(uniq[pos] == qg, pos, -1)
        worst = int(pd.Series(rg).value_counts().reindex(pd.unique(qg)).fillna(0).max())
        if r.shape[0] - worst < k:
            raise ValueError(f"masking leaves fewer than k={k} references for some query "
                             f"(largest excluded group has {worst} of {r.shape[0]} references)")
    chunk = _chunk(r.shape[0], 512)
    idx_out = np.empty((q.shape[0], k), dtype=np.int64)
    report = max(1, (q.shape[0] // chunk) // 10)
    sims = None
    with torch.no_grad():
        rt = torch.as_tensor(r).to(dev)
        rgt = torch.as_tensor(rg_code).to(dev) if use_groups else None
        for n, s in enumerate(range(0, q.shape[0], chunk)):
            e = min(s + chunk, q.shape[0])
            sims = torch.as_tensor(q[s:e]).to(dev) @ rt.T
            if same_set:
                rows = torch.arange(e - s, device=dev)
                sims[rows, rows + s] = -float("inf")       # the query itself
            if use_groups:
                bad = torch.as_tensor(qg_code[s:e]).to(dev)[:, None] == rgt[None, :]
                sims = sims.masked_fill(bad, -float("inf"))
                del bad
            idx_out[s:e] = torch.topk(sims, k=k, dim=1).indices.cpu().numpy()
            if n % report == 0:
                log(f"    top-{k}: {e:,}/{q.shape[0]:,} queries")
        del rt, rgt, sims
    _free_gpu()
    return idx_out


def _first_distinct(order_row, codes, forbidden, k):
    """Positions of the first k distinct groups along order_row, skipping the forbidden group."""
    g = codes[order_row]
    if forbidden is not None:
        keep = g != forbidden
        order_row, g = order_row[keep], g[keep]
    _, first = np.unique(g, return_index=True)
    first.sort()
    return order_row[first[:k]]


def topk_distinct_groups(query, reference, ref_groups, k_distinct, query_groups=None):
    """
    Top-k DISTINCT reference groups per query, by their closest member.
    Returns (idx [n, k_distinct] with -1 where a query found fewer groups, n_found [n]).

    The notebooks walk the full argsort of every query; here the first k distinct groups are taken from the
    DISTINCT_POOL nearest references (the same first elements of that argsort), a query that does not reach k groups
    there is redone on the DISTINCT_POOL2 nearest, and only a query still short is redone on its full argsort.
    """
    import torch
    dev = device()
    q, r = _unit_rows(query), _unit_rows(reference)
    rg = np.asarray(ref_groups)
    _, rg_code = np.unique(rg, return_inverse=True)
    qg_code = None
    if query_groups is not None:
        lookup = {g: c for g, c in zip(rg, rg_code)}
        qg_code = np.array([lookup.get(g, -1) for g in np.asarray(query_groups)])

    m = r.shape[0]
    pool = int(min(DISTINCT_POOL, m))
    pool2 = int(min(DISTINCT_POOL2, m))
    chunk = _chunk(m, 256)
    idx_out = np.full((q.shape[0], k_distinct), -1, dtype=np.int64)
    n_found = np.zeros(q.shape[0], dtype=int)
    n_redone = n_full = 0
    report = max(1, (q.shape[0] // chunk) // 10)
    sims = None
    with torch.no_grad():
        rt = torch.as_tensor(r).to(dev)
        rgt = torch.as_tensor(rg_code).to(dev)
        for n, s in enumerate(range(0, q.shape[0], chunk)):
            e = min(s + chunk, q.shape[0])
            sims = torch.as_tensor(q[s:e]).to(dev) @ rt.T
            if qg_code is not None:
                own = torch.as_tensor(qg_code[s:e]).to(dev)[:, None] == rgt[None, :]
                sims = sims.masked_fill(own, -float("inf"))
                del own
            top = torch.topk(sims, k=pool, dim=1).indices.cpu().numpy()
            redo = []
            for i in range(e - s):
                forbidden = qg_code[s + i] if qg_code is not None else None
                picked = _first_distinct(top[i], rg_code, forbidden, k_distinct)
                if len(picked) < k_distinct and pool < m:
                    redo.append(i)
                    continue
                n_found[s + i] = len(picked)
                idx_out[s + i, :len(picked)] = picked
            if redo:
                rsims = sims[torch.as_tensor(redo, device=dev)]
                still = list(range(len(redo)))
                if pool2 < m:
                    top2 = torch.topk(rsims, k=pool2, dim=1).indices.cpu().numpy()
                    still = []
                    for j, i in enumerate(redo):
                        forbidden = qg_code[s + i] if qg_code is not None else None
                        picked = _first_distinct(top2[j], rg_code, forbidden, k_distinct)
                        if len(picked) < k_distinct:
                            still.append(j)
                            continue
                        n_found[s + i] = len(picked)
                        idx_out[s + i, :len(picked)] = picked
                    del top2
                if still:
                    order = torch.argsort(rsims[torch.as_tensor(still, device=dev)], dim=1,
                                          descending=True).cpu().numpy()
                    for jj, j in enumerate(still):
                        i = redo[j]
                        forbidden = qg_code[s + i] if qg_code is not None else None
                        picked = _first_distinct(order[jj], rg_code, forbidden, k_distinct)
                        n_found[s + i] = len(picked)
                        idx_out[s + i, :len(picked)] = picked
                    del order
                del rsims
                n_redone += len(redo)
                n_full += len(still)
            if n % report == 0:
                log(f"    distinct top-{k_distinct}: {e:,}/{q.shape[0]:,} queries")
        del rt, rgt, sims
    _free_gpu()
    if n_redone:
        log(f"    {n_redone:,} queries needed more than {pool:,} references, {n_full:,} of them the full argsort")
    return idx_out, n_found


def _retrieval_metrics(correct, groups):
    """Micro (per profile) and macro (per perturbation) hit / precision / MRR@k."""
    has_match = correct.any(axis=1)
    first_match = np.argmax(correct, axis=1) + 1
    rr = np.zeros(len(correct), dtype=np.float32)
    rr[has_match] = 1.0 / first_match[has_match]
    per_pert = pd.DataFrame({"pert": groups, "hit": has_match.astype(float), "prec": correct.mean(axis=1),
                             "rr": rr}).groupby("pert").mean()
    return {"n_queries_with_hit": int(has_match.sum()),
            "hit_at_k": float(has_match.mean()),
            "precision_at_k": float(correct.mean()),
            "mrr_at_k": float(rr.mean()),
            "macro_hit_at_k": float(per_pert["hit"].mean()),
            "macro_precision_at_k": float(per_pert["prec"].mean()),
            "macro_mrr_at_k": float(per_pert["rr"].mean()),
            "n_perts_scored": int(len(per_pert))}


def within_set_table(reps, obs, head):
    """Every profile of the set queries the rest of the set (itself excluded);
    queries = profiles whose perturbation has >= 2 profiles in the set."""
    perts = obs.pert_id.to_numpy().astype(str)
    uniq, codes = np.unique(perts, return_inverse=True)      # sorted codes: same groups and order as the strings
    eligible = np.bincount(codes)[codes] >= 2
    q_codes = codes[eligible]
    counts = {"n_profiles": len(perts), "n_perturbations": len(uniq)}
    if "fold" in head:
        counts["n_total_queries"] = len(perts)
    counts.update(n_queries=int(eligible.sum()), n_singletons_excluded=int((~eligible).sum()))
    log(f"  within-set: {len(perts):,} profiles, {len(uniq):,} perturbations, {eligible.sum():,} queries")
    rows = []
    for name in REPRESENTATIONS:
        log(f"  within-set {name}")
        idx = topk_cosine(reps[name], reps[name], same_set=True)[eligible]
        for k in K_VALUES:
            correct = codes[idx[:, :k]] == q_codes[:, None]
            rows.append({**head, "representation": name, "k": k, **counts,
                         **_retrieval_metrics(correct, q_codes)})
        del idx
    return pd.DataFrame(rows)


def cross_set_table(reps_q, obs_q, reps_r, obs_r, head, n_name):
    """Section 6 of the HQ cell/dose/profile notebooks (and 5b of the no-CV one): held-out queries whose pert_id is
    also profiled in the reference set, against ALL reference profiles."""
    r_perts = obs_r.pert_id.to_numpy().astype(str)
    q_perts = obs_q.pert_id.to_numpy().astype(str)
    uniq, r_codes = np.unique(r_perts, return_inverse=True)
    eligible = np.isin(q_perts, uniq)
    q_codes = np.searchsorted(uniq, q_perts[eligible])
    counts = {n_name: len(q_perts), "n_queries": int(eligible.sum()),
              "n_unmatched_excluded": int((~eligible).sum())}
    log(f"  cross-set: {len(q_perts):,} queries, {eligible.sum():,} with the pert_id in the reference "
        f"({len(r_perts):,} profiles)")
    rows = []
    if not eligible.any():
        return pd.DataFrame(rows)
    for name in REPRESENTATIONS:
        log(f"  cross-set {name}")
        idx = topk_cosine(reps_q[name][eligible], reps_r[name])
        for k in K_VALUES:
            correct = r_codes[idx[:, :k]] == q_codes[:, None]
            rows.append({**head, "representation": name, "k": k, **counts,
                         **_retrieval_metrics(correct, q_codes)})
        del idx
    return pd.DataFrame(rows)


# ===================================================================================================== MoA
def moa_recovery_table(reps_q, obs_q, reps_r, obs_r, moa_map, exclude_own, perm_seed, head):
    """
    MoA recovery over DISTINCT reference perturbations: top-k distinct reference perturbations per query; hit = >= 1 shared MoA term. exclude_own masks the
    query's own pert_id out of the reference. The permuted reference shuffles MoA sets between perturbations.
    """
    pid_r_all = obs_r.pert_id.to_numpy().astype(str)
    elig_ref = np.flatnonzero(pd.Series(pid_r_all).isin(moa_map.keys()).to_numpy())
    if len(elig_ref) < 10:
        return pd.DataFrame()
    pid_ref = pid_r_all[elig_ref]
    uniq_keys, inv = np.unique(pid_ref, return_inverse=True)
    key_sets = [frozenset(moa_map.get(k, ())) for k in uniq_keys]
    perm = np.random.default_rng(perm_seed).permutation(len(uniq_keys))

    term_perts = {}
    for key, st in zip(uniq_keys, key_sets):
        for t in st:
            term_perts.setdefault(t, set()).add(key)
    n_ref_perts = len(uniq_keys)

    pid_q_all = obs_q.pert_id.to_numpy().astype(str)
    elig_q = np.flatnonzero(pd.Series(pid_q_all).isin(moa_map.keys()).to_numpy())
    if len(elig_q) < 10:
        return pd.DataFrame()
    pid_q = pid_q_all[elig_q]
    support_of = {}
    for p in np.unique(pid_q):
        s = frozenset(moa_map.get(p, ()))
        support_of[p] = (len(set().union(*[term_perts.get(t, set()) for t in s]) - ({p} if exclude_own else set()))
                         if s else 0)
    support = np.array([support_of[p] for p in pid_q], dtype=float)
    hittable = support > 0
    n_unhittable = int((~hittable).sum())
    elig_q, pid_q, support = elig_q[hittable], pid_q[hittable], support[hittable]
    if len(elig_q) < 10:
        return pd.DataFrame()
    avail = float(n_ref_perts - (1 if exclude_own else 0))
    assert avail >= max(ANN_K_DISTINCT), f"reference supplies only {avail:.0f} distinct perturbations"
    log(f"  MoA recovery: {len(elig_q):,} queries, {n_ref_perts:,} reference perturbations"
        + (f" ({n_unhittable:,} unhittable dropped)" if n_unhittable else ""))

    # perturbation x perturbation shared-term counts (exact integers) replace the per-neighbour set operations
    uq, q_code = np.unique(pid_q, return_inverse=True)
    q_sets = [frozenset(moa_map.get(p, ())) for p in uq]
    terms = sorted(set().union(*key_sets, *q_sets))
    term_ix = {t: i for i, t in enumerate(terms)}

    def incidence(sets):
        mat = np.zeros((len(sets), len(terms)), dtype=np.float64)
        for i, st in enumerate(sets):
            mat[i, [term_ix[t] for t in st]] = 1.0
        return mat

    Q, R = incidence(q_sets), incidence(key_sets)
    inter = np.rint(Q @ R.T).astype(np.int64)
    union = Q.sum(axis=1).astype(np.int64)[:, None] + R.sum(axis=1).astype(np.int64)[None, :] - inter
    jac_tab = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    del Q, R

    rows = []
    for rep in REPRESENTATIONS:
        log(f"  MoA recovery {rep}")
        idx, n_found = topk_distinct_groups(reps_q[rep][elig_q], reps_r[rep][elig_ref], pid_ref,
                                            k_distinct=max(ANN_K_DISTINCT),
                                            query_groups=pid_q if exclude_own else None)
        if (n_found >= min(ANN_K_DISTINCT)).sum() < 10:
            continue
        valid = np.arange(idx.shape[1])[None, :] < n_found[:, None]
        ref_key = inv[np.where(idx >= 0, idx, 0)]
        qi = q_code[:, None]
        match = (inter[qi, ref_key] > 0) & valid
        jacc = np.where(valid, jac_tab[qi, ref_key], 0.0).astype(np.float32)
        match_r = (inter[qi, perm[ref_key]] > 0) & valid
        jacc_r = np.where(valid, jac_tab[qi, perm[ref_key]], 0.0).astype(np.float32)

        def _m(m, j, k, sel):
            """Metrics at depth k, over the queries that reached k groups."""
            keys = pid_q[sel]
            c = m[sel][:, :k]
            hh = c.any(axis=1)
            first = np.argmax(c, axis=1) + 1
            rr = np.zeros(len(c), dtype=np.float32)
            rr[hh] = 1.0 / first[hh]
            jc = j[sel][:, :k].mean(axis=1)
            pk = pd.DataFrame({"key": keys, "hit": hh.astype(float), "prec": c.mean(axis=1), "rr": rr,
                               "jac": jc}).groupby("key").mean()
            return {"hit": float(hh.mean()), "precision": float(c.mean()), "mrr": float(rr.mean()),
                    "jaccard": float(jc.mean()), "macro_hit": float(pk["hit"].mean()),
                    "macro_precision": float(pk["prec"].mean()), "macro_mrr": float(pk["rr"].mean()),
                    "macro_jaccard": float(pk["jac"].mean())}

        for k in ANN_K_DISTINCT:
            sel = n_found >= k
            if sel.sum() < 10:
                continue
            real, rand = _m(match, jacc, k, sel), _m(match_r, jacc_r, k, sel)
            an_k = 1.0 - hypergeom.pmf(0, int(avail), support[sel].astype(int), min(k, int(avail)))
            rows.append({
                **head, "representation": rep, "k": k,
                "n_queries": int(sel.sum()),
                "n_queries_short_dropped": int((~sel).sum()),
                "median_groups_found": float(np.median(n_found)),
                "n_queries_unhittable_dropped": n_unhittable,
                "n_ref_perturbations": int(n_ref_perts),
                "median_query_support_perts": float(np.median(support[sel])),
                "analytic_random_hit_at_k": float(np.mean(an_k)),
                "analytic_random_macro_hit_at_k": float(
                    pd.DataFrame({"key": pid_q[sel], "a": an_k}).groupby("key")["a"].mean().mean()),
                **{f"{m}_at_k": real[m] for m in ("hit", "precision", "mrr", "jaccard")},
                **{f"macro_{m}_at_k": real[f"macro_{m}"] for m in ("hit", "precision", "mrr", "jaccard")},
                **{f"permuted_{m}_at_k": rand[m] for m in ("hit", "precision", "mrr", "jaccard")},
                **{f"permuted_macro_{m}_at_k": rand[f"macro_{m}"] for m in ("hit", "precision", "mrr", "jaccard")},
            })
        del idx, match, jacc, match_r, jacc_r
    return pd.DataFrame(rows)


# ============================================================================================ chemistry / CC
def sample_one_per_pert(obs, seed, col="pert_id"):
    """Row positions of one randomly chosen profile per perturbation."""
    s = obs[col].astype(str).reset_index(drop=True)
    return s.groupby(s, sort=False).sample(n=1, random_state=seed).index.to_numpy()


def _unit64(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def cosine_cross(a, b):
    """scipy cdist(a, b, "cosine") as a float64 matrix product, [len(a), len(b)]."""
    s = _unit64(a) @ _unit64(b).T
    np.clip(s, -1.0, 1.0, out=s)
    return np.subtract(1.0, s, out=s)


def condensed(mat):
    """Upper triangle (i < j) of a square matrix in scipy.pdist order."""
    n = mat.shape[0]
    out = np.empty(n * (n - 1) // 2, dtype=mat.dtype)
    pos = 0
    for i in range(n - 1):
        out[pos:pos + n - 1 - i] = mat[i, i + 1:]
        pos += n - 1 - i
    return out


def cosine_condensed(a):
    """scipy pdist(a, "cosine")."""
    return condensed(cosine_cross(a, a))


def auroc_top_percent(d_emb, d_ref, percent=TOP_PERCENT):
    """AUROC only: positives = pairs below the `percent` percentile of the
    reference distances; score = 1 - embedding distance."""
    threshold = np.percentile(d_ref, percent)
    y_true = d_ref < threshold
    info = {"pos_threshold": float(threshold), "n_positives": int(y_true.sum()),
            "frac_positives": float(y_true.mean()), "n_tied_at_threshold": int((d_ref == threshold).sum())}
    return float(roc_auc_score(y_true.astype(np.int8), 1 - d_emb)), info


def _same_id(a, b):
    """[len(a), len(b)] mask of equal identifiers."""
    _, codes = np.unique(np.concatenate([a, b]), return_inverse=True)
    return codes[:len(a), None] == codes[None, len(a):]


class Fingerprints:
    """Morgan fingerprints (radius 2, 2048 bits) per pert_id from cmp_info canonical_smiles, parsed once."""

    def __init__(self, cmp_info):
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, DataStructs
        RDLogger.DisableLog("rdApp.*")
        self.Chem, self.AllChem, self.DataStructs = Chem, AllChem, DataStructs
        sm = cmp_info.dropna(subset=["canonical_smiles"])
        sm = sm[sm["canonical_smiles"] != "restricted"]
        self.smiles = dict(zip(sm["pert_id"], sm["canonical_smiles"]))
        self.cache = {}

    def get(self, pert_id):
        if pert_id not in self.cache:
            smi = self.smiles.get(pert_id)
            mol = self.Chem.MolFromSmiles(smi) if smi else None
            self.cache[pert_id] = (None if mol is None else
                                   self.AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
        return self.cache[pert_id]

    def cross(self, fps_a, fps_b):
        """Tanimoto distances, [len(a), len(b)]."""
        out = np.empty((len(fps_a), len(fps_b)), dtype=np.float32)
        for i, fp in enumerate(fps_a):
            out[i] = 1.0 - np.asarray(self.DataStructs.BulkTanimotoSimilarity(fp, fps_b), dtype=np.float32)
        return out

    def upper(self, fps):
        """Upper-triangle Tanimoto distances, in scipy.pdist order."""
        out = [1.0 - np.asarray(self.DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]), dtype=np.float32)
               for i in range(len(fps) - 1)]
        return np.concatenate(out) if out else np.array([], dtype=np.float32)


def _recap_row(head, rep, auc, info, n_pairs, n_a, n_b):
    return {**head, "representation": rep, "auroc": auc, "n_pairs": int(n_pairs), "n_compounds_a": int(n_a),
            "n_compounds_b": int(n_b), **info}


def chemistry_table(fp, sets, arm, head):
    """
    Chemistry recapitulation, one profile per compound (5 sampling seeds).
    sets = (reps_te, obs_te, reps_tr, obs_tr): held-out x training compounds, same-pert_id pairs dropped;
    sets = (reps_all, obs_all): all compounds pooled (arm "all", the no-CV reference).
    """
    rows = []
    for seed in range(N_CHEM_SEEDS):
        picks = []
        for reps, obs in zip(sets[0::2], sets[1::2]):
            s = sample_one_per_pert(obs, seed)
            pid = obs.pert_id.astype(str).to_numpy()[s]
            ok = np.array([fp.get(p) is not None for p in pid])
            picks.append((reps, s[ok], pid[ok]))
        if any(len(p[2]) < 50 for p in picks):
            continue
        if len(picks) == 2:
            (reps_a, s_a, pid_a), (reps_b, s_b, pid_b) = picks
            keep = ~_same_id(pid_a, pid_b)
            d_ref = fp.cross([fp.get(p) for p in pid_a], [fp.get(p) for p in pid_b])[keep]
            mats = {rep: (reps_a[rep][s_a], reps_b[rep][s_b]) for rep in REPRESENTATIONS}
            n_a, n_b = len(pid_a), len(pid_b)
        else:
            (reps_a, s_a, pid_a), = picks
            d_ref = fp.upper([fp.get(p) for p in pid_a])
            mats = {rep: (reps_a[rep][s_a], None) for rep in REPRESENTATIONS}
            n_a = n_b = len(pid_a)
        aucs = []
        for rep, (a, b) in mats.items():
            d_emb = cosine_condensed(a) if b is None else cosine_cross(a, b)[keep]
            auc, info = auroc_top_percent(d_emb, d_ref)
            rows.append(_recap_row({**head, "seed": seed, "arm": arm}, rep, auc, info, len(d_ref), n_a, n_b))
            aucs.append(f"{rep}={auc:.3f}")
            del d_emb
        log(f"  chemistry seed {seed}: {len(d_ref):,} pairs  " + "  ".join(aucs))
        del d_ref
    return pd.DataFrame(rows)


def load_cc_space(cc_root, space, lincs_inchikeys):
    """inchi_key -> row of the CC sign3 matrix (inferred signatures), restricted to LINCS compounds."""
    path = Path(cc_root) / CC_SPACES[space] / "sign3" / "sign3.h5"
    with h5py.File(path, "r") as h:
        keys = h["keys"][:].astype(str)
        rows = np.flatnonzero(np.isin(keys, lincs_inchikeys))
        sig = h["V"][rows, :].astype(np.float32)
    return {k: i for i, k in enumerate(keys[rows])}, sig


def cc_table(cc_data, pert2inchi, sets, arm, head):
    """
    Chemical Checker recapitulation, one profile per InChIKey (5 seeds), CC sign3 cosine distance as reference.
    sets as in chemistry_table; held-out x training pairs of the same InChIKey are dropped.
    """
    rows = []
    obs_list = [obs.assign(inchi_key=obs.pert_id.astype(str).map(pert2inchi)) for obs in sets[1::2]]
    reps_list = list(sets[0::2])
    for sp, (key2row, sig) in cc_data.items():
        annotated = []
        for reps, obs in zip(reps_list, obs_list):
            idx = np.flatnonzero(obs.inchi_key.isin(key2row.keys()).to_numpy())
            annotated.append((reps, idx, obs.iloc[idx].reset_index(drop=True)))
        if any(len(a[1]) < 100 for a in annotated):
            log(f"  CC {sp}: too few annotated profiles, skipped")
            continue
        for seed in range(N_CC_SEEDS):
            picks = []
            for reps, idx, o in annotated:
                s = sample_one_per_pert(o, seed, col="inchi_key")
                picks.append((reps, idx[s], o.inchi_key.to_numpy()[s]))
            if any(len(p[1]) < 50 for p in picks):
                continue
            if len(picks) == 2:
                (reps_a, g_a, ik_a), (reps_b, g_b, ik_b) = picks
                keep = ~_same_id(ik_a, ik_b)
                d_ref = cosine_cross(sig[[key2row[k] for k in ik_a]], sig[[key2row[k] for k in ik_b]])[keep]
                mats = {rep: (reps_a[rep][g_a], reps_b[rep][g_b]) for rep in REPRESENTATIONS}
                n_a, n_b = len(ik_a), len(ik_b)
            else:
                (reps_a, g_a, ik_a), = picks
                d_ref = cosine_condensed(sig[[key2row[k] for k in ik_a]])
                mats = {rep: (reps_a[rep][g_a], None) for rep in REPRESENTATIONS}
                n_a = n_b = len(ik_a)
            aucs = []
            for rep, (a, b) in mats.items():
                d_emb = cosine_condensed(a) if b is None else cosine_cross(a, b)[keep]
                auc, info = auroc_top_percent(d_emb, d_ref)
                rows.append(_recap_row({**head, "seed": seed, "space": sp, "arm": arm}, rep, auc, info,
                                       len(d_ref), n_a, n_b))
                aucs.append(f"{rep}={auc:.3f}")
                del d_emb
            log(f"  CC {sp} seed {seed}: {len(d_ref):,} pairs  " + "  ".join(aucs))
            del d_ref
    return pd.DataFrame(rows)


# =================================================================================== genetic perturbations
# Design of panel F of 06_Baselines/05_all_baselines_figures.ipynb: units are the reagents
# (pert_id); in each of GENE_SEEDS draws one random profile per reagent is selected; positives are every pair of
# different reagents against the same gene; negatives are a fixed sample of GENE_NEGATIVE_RATIO different-gene reagent
# pairs per positive (seed GENE_NEGATIVE_SEED), the same pairs in every draw and for every representation. Score =
# cosine similarity of the two selected profiles; AUROC per draw, for all pairs and for the pairs whose two selected
# profiles come from different cell lines; the tables give the mean (and SD) over the draws.
# No CV: reagents of genes targeted by >= 2 reagents, pairs within the set (as the notebook). Fold runs: held-out
# reagent x training reagent pairs, units = the reagents with at least one positive partner in the other set.
GENE_SEEDS = list(range(10))
GENE_NEGATIVE_RATIO = 10
GENE_NEGATIVE_SEED = 12345
GENE_MISSING = {"", "nan", "none", "null", "na", "n/a", "<na>", "restricted"}


def _recorded(values):
    """known_recorded() of the baselines notebook: not missing, not a missing token, not -666."""
    text = pd.Series(values).astype("string").str.strip()
    bad = text.isna() | text.str.lower().isin(GENE_MISSING).fillna(True)
    bad |= pd.to_numeric(text, errors="coerce").eq(-666).fillna(False)
    return (~bad).to_numpy(dtype=bool)


def reagent_set(obs, mod):
    """Rows of one genetic modality with a recorded pert_id, target gene and cell line, and reagent -> gene."""
    rows = np.flatnonzero((obs.pert_type.astype(str) == mod).to_numpy() & _recorded(obs.pert_id)
                          & _recorded(obs.cmap_name) & _recorded(obs.cell_iname))
    pert = obs.pert_id.astype(str).str.strip().to_numpy()[rows]
    gene = obs.cmap_name.astype(str).str.strip().to_numpy()[rows]
    if (pd.Series(gene).groupby(pert).nunique() > 1).any():
        raise ValueError(f"{mod}: a reagent maps to multiple genes")
    return rows, pert, pd.Series(gene, index=pert).groupby(level=0).first()


def one_profile_per_reagent(rows, pert, units, seed):
    """Row of one random profile per reagent of `units` (sorted), as sample_one() of the baselines notebook."""
    s = pd.Series(pert, index=rows)
    s = s[s.isin(set(units))]
    pick = s.groupby(s, sort=False).sample(n=1, random_state=int(seed)).sort_values()
    if not np.array_equal(pick.to_numpy(), units):
        raise ValueError("selected reagents do not match the reference ordering")
    return pick.index.to_numpy()


def different_gene_negatives(genes, n_requested, seed):
    """different_gene_negatives() of the baselines notebook: uniform distinct unordered different-gene pairs."""
    genes = np.asarray(genes)
    n = len(genes)
    counts = pd.Series(genes).value_counts().to_numpy()
    n_available = n * (n - 1) // 2 - int(np.sum(counts * (counts - 1) // 2))
    target = min(int(n_requested), n_available)
    if target == 0:
        raise ValueError("No different-gene negative pairs.")
    if n * (n - 1) // 2 <= 1_000_000 or target == n_available:
        i, j = np.triu_indices(n, 1)
        valid = np.flatnonzero(genes[i] != genes[j])
        chosen = np.random.default_rng(seed).choice(valid, size=target, replace=False)
        return i[chosen], j[chosen]
    rng = np.random.default_rng(seed)
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < target:
        batch = max(1000, 2 * (target - len(keys)))
        a, b = rng.integers(n, size=(2, batch))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        valid = (lo != hi) & (genes[lo] != genes[hi])
        candidate = np.unique(lo[valid] * n + hi[valid])
        fresh = np.setdiff1d(candidate, keys, assume_unique=True)
        if len(fresh) > target - len(keys):
            fresh = rng.choice(fresh, target - len(keys), replace=False)
        keys = np.union1d(keys, fresh)
    return keys // n, keys % n


def cross_gene_negatives(q_genes, r_genes, n_requested, seed):
    """Uniform distinct (query, reference) reagent pairs against different genes."""
    q_genes, r_genes = np.asarray(q_genes), np.asarray(r_genes)
    nq, nr = len(q_genes), len(r_genes)
    qc, rc = pd.Series(q_genes).value_counts(), pd.Series(r_genes).value_counts()
    n_available = nq * nr - int((qc * rc.reindex(qc.index, fill_value=0)).sum())
    target = min(int(n_requested), n_available)
    if target == 0:
        raise ValueError("No different-gene negative pairs.")
    rng = np.random.default_rng(seed)
    if nq * nr <= 20_000_000:
        i, j = np.divmod(np.arange(nq * nr, dtype=np.int64), nr)
        valid = np.flatnonzero(q_genes[i] != r_genes[j])
        chosen = rng.choice(valid, size=target, replace=False)
        return i[chosen], j[chosen]
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < target:
        batch = max(1000, 2 * (target - len(keys)))
        a, b = rng.integers(nq, size=batch), rng.integers(nr, size=batch)
        valid = q_genes[a] != r_genes[b]
        candidate = np.unique(a[valid] * nr + b[valid])
        fresh = np.setdiff1d(candidate, keys, assume_unique=True)
        if len(fresh) > target - len(keys):
            fresh = rng.choice(fresh, target - len(keys), replace=False)
        keys = np.union1d(keys, fresh)
    return keys // nr, keys % nr


def _pair_cosine(Eq, Er, i, j, chunk=50_000):
    """Cosine similarity of the unit-norm rows Eq[i] and Er[j]."""
    out = np.empty(len(i), dtype=np.float64)
    for start in range(0, len(i), chunk):
        end = min(start + chunk, len(i))
        out[start:end] = np.einsum("ij,ij->i", Eq[i[start:end]], Er[j[start:end]])
    return np.clip(out, -1.0, 1.0)


def gene_table(reps_q, obs_q, reps_r, obs_r, head, query_split=None, self_ref=False):
    """
    Target-gene recapitulation by genetic modality, with the design of panel F of 06_Baselines/05_all_baselines_figures.ipynb
    (see GENE_SEEDS above): auroc_gene = different reagents against the same gene vs different-gene reagent pairs,
    all pairs; auroc_gene_diff_cell = the same pairs restricted to selected profiles from different cell lines.
    Fold runs: held-out reagents vs training reagents; self_ref (no CV): reagents of the set among themselves.
    """
    rows_out = []
    for mod in GENETIC_MODALITIES:
        r_rows, r_pert, r_gene_of = reagent_set(obs_r, mod)
        if len(r_rows) < 100:
            continue
        if self_ref:
            gene = r_gene_of[r_gene_of.isin(r_gene_of.value_counts()[lambda x: x >= 2].index)]
            units = np.array(sorted(gene.index), dtype=str)
            genes = gene.loc[units].to_numpy()
            pi, pj = [], []
            for idx in pd.Series(np.arange(len(units))).groupby(genes).indices.values():
                a, b = np.triu_indices(len(idx), 1)
                pi.append(idx[a])
                pj.append(idx[b])
            pi, pj = np.concatenate(pi), np.concatenate(pj)
            ni, nj = different_gene_negatives(genes, GENE_NEGATIVE_RATIO * len(pi), GENE_NEGATIVE_SEED)
            q_rows, q_pert, q_units, r_units = r_rows, r_pert, units, units
            counts = {"n_query_profiles": len(r_rows), "n_ref_profiles": len(r_rows),
                      "n_query_reagents": len(units), "n_ref_reagents": len(units),
                      "n_genes": int(len(set(genes)))}
            log(f"  gene {mod}: {len(r_rows):,} profiles, {len(units):,} reagents of {len(set(genes)):,} genes "
                f"with >= 2 reagents")
        else:
            q_rows, q_pert, q_gene_of = reagent_set(obs_q, mod)
            if len(q_rows) < 100:
                continue
            # (query reagent, reference reagent) positives: same gene, different reagent
            r_all = np.array(sorted(r_gene_of.index), dtype=str)
            r_by_gene = pd.Series(np.arange(len(r_all))).groupby(r_gene_of.loc[r_all].to_numpy()).indices
            q_all = np.array(sorted(q_gene_of.index), dtype=str)
            pos_q, pos_r = [], []
            for i, (unit, g) in enumerate(zip(q_all, q_gene_of.loc[q_all].to_numpy())):
                partners = r_by_gene.get(g)
                if partners is not None:
                    partners = partners[r_all[partners] != unit]
                    pos_q.append(np.full(len(partners), i))
                    pos_r.append(partners)
            pos_q = np.concatenate(pos_q) if pos_q else np.array([], int)
            pos_r = np.concatenate(pos_r) if pos_r else np.array([], int)
            q_units, r_units = q_all[np.unique(pos_q)], r_all[np.unique(pos_r)]
            shared = len(set(q_gene_of.loc[q_units]))
            if shared < 20:
                log(f"  gene {mod}: only {shared} genes with a cross-set positive, skipped")
                continue
            q_index = pd.Series(np.arange(len(q_units)), index=q_units)
            r_index = pd.Series(np.arange(len(r_units)), index=r_units)
            pi, pj = q_index[q_all[pos_q]].to_numpy(), r_index[r_all[pos_r]].to_numpy()
            ni, nj = cross_gene_negatives(q_gene_of.loc[q_units].to_numpy(), r_gene_of.loc[r_units].to_numpy(),
                                          GENE_NEGATIVE_RATIO * len(pi), GENE_NEGATIVE_SEED)
            counts = {"n_query_profiles": len(q_rows), "n_ref_profiles": len(r_rows),
                      "n_query_reagents": len(q_units), "n_ref_reagents": len(r_units), "n_genes": int(shared)}
            log(f"  gene {mod}: {len(q_units):,} held-out reagents vs {len(r_units):,} training reagents, "
                f"{shared:,} genes")
        pair_i, pair_j = np.r_[pi, ni], np.r_[pj, nj]
        y = np.r_[np.ones(len(pi), dtype=bool), np.zeros(len(ni), dtype=bool)]
        counts.update(n_positive_pairs=int(len(pi)), n_negative_pairs=int(len(ni)))
        q_cell_all = obs_q.cell_iname.astype(str).to_numpy()
        r_cell_all = obs_r.cell_iname.astype(str).to_numpy()
        selections = {seed: (one_profile_per_reagent(q_rows, q_pert, q_units, seed),
                             one_profile_per_reagent(r_rows, r_pert, r_units, seed)) for seed in GENE_SEEDS}
        for rep in REPRESENTATIONS:
            auc_all, auc_cell, coverage = [], [], []
            for seed in GENE_SEEDS:
                q_sel, r_sel = selections[seed]
                Eq, Er = _unit64(reps_q[rep][q_sel]), _unit64(reps_r[rep][r_sel])
                score = _pair_cosine(Eq, Er, pair_i, pair_j)
                cross_cell = q_cell_all[q_sel][pair_i] != r_cell_all[r_sel][pair_j]
                auc_all.append(float(roc_auc_score(y, score)))
                yc = y[cross_cell]
                auc_cell.append(float(roc_auc_score(yc, score[cross_cell])) if 0 < yc.sum() < len(yc) else np.nan)
                coverage.append(float(yc.sum() / y.sum()))
                del Eq, Er, score
            rows_out.append({**head, "modality": mod, **({"query_split": query_split} if query_split else {}),
                             "representation": rep, **counts, "n_draws": len(GENE_SEEDS),
                             "auroc_gene": float(np.mean(auc_all)), "auroc_gene_sd": float(np.std(auc_all, ddof=1)),
                             "auroc_gene_diff_cell": float(np.nanmean(auc_cell)),
                             "auroc_gene_diff_cell_sd": float(np.nanstd(auc_cell, ddof=1)),
                             "positive_coverage_diff_cell": float(np.mean(coverage))})
            log(f"    {rep}: target-gene AUROC {np.mean(auc_all):.3f} (different cell lines {np.nanmean(auc_cell):.3f})")
    return pd.DataFrame(rows_out)


def load_pathway_maps(args):
    """gene -> set of CORUM complexes / Reactome / KEGG pathways (Enrichr gene sets, size 5-200) and GO terms
    (pert2go.pkl, unfiltered)."""
    paths = {name: Path(args.pathway_dir) / f for name, f in PATHWAY_FILES.items()}
    paths["GO"] = Path(args.go_map)
    maps = {}
    for name in PATHWAY_SOURCES:
        raw = pickle.load(open(paths[name], "rb"))
        maps[name] = {g: set(v) for g, v in raw.items() if len(v)}
        log(f"  {name}: {len(maps[name]):,} genes annotated")
    return maps


def _term_overlap(q_sets, r_sets):
    """Shared-term counts [len(q_sets), len(r_sets)] (exact integers) and set sizes."""
    import scipy.sparse as sp
    terms = {}
    for s in list(q_sets) + list(r_sets):
        for t in s:
            terms.setdefault(t, len(terms))

    def incidence(sets):
        indptr = np.cumsum([0] + [len(s) for s in sets])
        indices = np.fromiter((terms[t] for s in sets for t in s), dtype=np.int64, count=int(indptr[-1]))
        return sp.csr_matrix((np.ones(len(indices), dtype=np.int64), indices, indptr), shape=(len(sets), len(terms)))

    Q, R = incidence(q_sets), incidence(r_sets)
    inter = np.asarray((Q @ R.T).todense(), dtype=np.int64)
    return inter, np.array([len(s) for s in q_sets]), np.array([len(s) for s in r_sets])


def pathway_table(reps_q, obs_q, reps_r, obs_r, maps, exclude_own, perm_base, head, query_split=None,
                  self_ref=False):
    """
    CORUM / Reactome / KEGG / GO recovery of genetic perturbations:
    per modality, queries and references are the profiles of that modality whose target gene (cmap_name) has an
    annotation; top-100 nearest reference profiles; hit = >= 1 shared set, Jaccard = set overlap of the two genes.
    exclude_own masks the query's own pert_id out of the reference (cell line, no CV); the permuted reference shuffles
    the annotation between genes (seed: perm_base + hash(source) % 97, as in the notebooks, so it changes between
    Python sessions). self_ref (no CV): the modality's annotated profiles are both queries and references.
    """
    pid_r_all = obs_r.pert_id.to_numpy().astype(str)
    key_r_all = obs_r.cmap_name.to_numpy().astype(str)
    pt_r = obs_r.pert_type.to_numpy().astype(str)
    pid_q_all = obs_q.pert_id.to_numpy().astype(str)
    key_q_all = obs_q.cmap_name.to_numpy().astype(str)
    pt_q = obs_q.pert_type.to_numpy().astype(str)
    rows = []
    for mod in GENETIC_MODALITIES:
        mod_r = pt_r == mod
        if mod_r.sum() < 100:
            continue
        mod_q = mod_r if self_ref else (pt_q == mod)
        for tag in PATHWAY_SOURCES:
            mapping = maps[tag]
            ref_pool = np.flatnonzero(mod_r)
            elig_ref = ref_pool[pd.Series(key_r_all[ref_pool]).isin(mapping.keys()).to_numpy()]
            if len(elig_ref) < 10:
                log(f"  pathway {mod} {tag}: too few annotated references, skipped")
                continue
            key_ref, pid_ref = key_r_all[elig_ref], pid_r_all[elig_ref]
            uniq_keys, inv = np.unique(key_ref, return_inverse=True)
            perm = np.random.default_rng(perm_base + hash(tag) % 97).permutation(len(uniq_keys))

            if self_ref:
                elig_q = elig_ref.copy()
            else:
                if mod_q.sum() < 100:
                    continue
                q_pool = np.flatnonzero(mod_q)
                elig_q = q_pool[pd.Series(key_q_all[q_pool]).isin(mapping.keys()).to_numpy()]
                if len(elig_q) < 10:
                    continue
            n_available = len(elig_q)
            key_q, pid_q = key_q_all[elig_q], pid_q_all[elig_q]

            uq, q_code = np.unique(key_q, return_inverse=True)
            inter, size_q, size_r = _term_overlap([mapping[k] for k in uq], [mapping[k] for k in uniq_keys])
            shares = inter > 0
            # support: reference profiles sharing >= 1 set with the query's gene, minus its own pert_id's profiles
            n_rows_key = np.bincount(inv, minlength=len(uniq_keys))
            support = (shares.astype(np.int64) @ n_rows_key)[q_code].astype(float)
            if exclude_own:
                own_rows = pd.DataFrame({"pid": pid_ref, "key": inv}).groupby(["pid", "key"]).size()
                own_by_pid = {p: (g.index.get_level_values("key").to_numpy(), g.to_numpy())
                              for p, g in own_rows.groupby(level="pid")}
                pairs = pd.DataFrame({"pid": pid_q, "qk": q_code})
                uniq_pairs = pairs.drop_duplicates()
                own_share = {}
                for p, qk in zip(uniq_pairs.pid.to_numpy(), uniq_pairs.qk.to_numpy()):
                    keys, cnt = own_by_pid.get(p, (np.array([], int), np.array([], int)))
                    own_share[(p, qk)] = int((shares[qk, keys] * cnt).sum())
                support -= np.array([own_share[(p, qk)] for p, qk in zip(pid_q, q_code)], dtype=float)

            hittable = support > 0
            n_unhittable = int((~hittable).sum())
            if n_unhittable:
                elig_q, key_q, pid_q = elig_q[hittable], key_q[hittable], pid_q[hittable]
                q_code, support = q_code[hittable], support[hittable]
            if len(elig_q) < 10:
                continue
            if exclude_own:
                own_n = pd.Series(pid_ref).value_counts()
                n_ref_avail = len(elig_ref) - own_n.reindex(pid_q).fillna(0).to_numpy()
            else:
                n_ref_avail = np.full(len(elig_q), len(elig_ref), dtype=float)
            n_ref_avail = np.maximum(n_ref_avail, 1.0)
            support_frac = support / n_ref_avail
            log(f"  pathway {mod} {tag}: {len(elig_q):,}"
                f"{'' if len(elig_q) == n_available else f'/{n_available:,}'} queries, {len(elig_ref):,} references"
                + (f" ({n_unhittable:,} unhittable dropped)" if n_unhittable else ""))

            union = size_q[:, None] + size_r[None, :] - inter
            jac_tab = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
            for rep in REPRESENTATIONS:
                idx = topk_cosine(reps_q[rep][elig_q], reps_r[rep][elig_ref], k=TOPK,
                                  query_groups=pid_q if exclude_own else None,
                                  ref_groups=pid_ref if exclude_own else None)
                ref_key = inv[idx]
                qi = q_code[:, None]
                match, jacc = inter[qi, ref_key] > 0, jac_tab[qi, ref_key].astype(np.float32)
                match_r, jacc_r = inter[qi, perm[ref_key]] > 0, jac_tab[qi, perm[ref_key]].astype(np.float32)

                def _metrics(m, j, k):
                    correct = m[:, :k]
                    has_hit = correct.any(axis=1)
                    first = np.argmax(correct, axis=1) + 1
                    rr = np.zeros(len(correct), dtype=np.float32)
                    rr[has_hit] = 1.0 / first[has_hit]
                    jac = j[:, :k].mean(axis=1)
                    per_key = pd.DataFrame({"key": key_q, "hit": has_hit.astype(float), "prec": correct.mean(axis=1),
                                            "rr": rr, "jac": jac}).groupby("key").mean()
                    return {"hit": float(has_hit.mean()), "precision": float(correct.mean()),
                            "mrr": float(rr.mean()), "jaccard": float(jac.mean()), "n_hit": int(has_hit.sum()),
                            "macro_hit": float(per_key["hit"].mean()),
                            "macro_precision": float(per_key["prec"].mean()),
                            "macro_mrr": float(per_key["rr"].mean()), "macro_jaccard": float(per_key["jac"].mean()),
                            "n_keys_scored": int(len(per_key))}

                for k in PATHWAY_K:
                    if k > idx.shape[1]:
                        continue
                    real, rand = _metrics(match, jacc, k), _metrics(match_r, jacc_r, k)
                    an_k = 1.0 - hypergeom.pmf(0, n_ref_avail.astype(int), support.astype(int),
                                               min(k, int(n_ref_avail.min())))
                    rows.append({
                        **head, "modality": mod, "source": tag,
                        **({"query_split": query_split} if query_split else {}),
                        "representation": rep, "k": k,
                        "n_queries": int(idx.shape[0]),
                        "n_queries_available": int(n_available),
                        "n_queries_unhittable_dropped": n_unhittable,
                        "n_refs": int(len(elig_ref)),
                        "median_query_support": float(np.median(support)),
                        "median_query_support_frac": float(np.median(support_frac)),
                        "analytic_random_hit_at_k": float(np.mean(an_k)),
                        "analytic_random_macro_hit_at_k": float(
                            pd.DataFrame({"key": key_q, "a": an_k}).groupby("key")["a"].mean().mean()),
                        "n_queries_with_hit": real["n_hit"],
                        **{f"{m}_at_k": real[m] for m in ("hit", "precision", "mrr", "jaccard")},
                        **{f"macro_{m}_at_k": real[f"macro_{m}"] for m in ("hit", "precision", "mrr", "jaccard")},
                        "n_keys_scored": real["n_keys_scored"],
                        **{f"permuted_{m}_at_k": rand[m] for m in ("hit", "precision", "mrr", "jaccard")},
                        **{f"permuted_macro_{m}_at_k": rand[f"macro_{m}"]
                           for m in ("hit", "precision", "mrr", "jaccard")},
                    })
                log(f"    {rep}: Jaccard@10 {[r['jaccard_at_k'] for r in rows[-len(PATHWAY_K):] if r['k'] == 10]}")
                del idx, match, jacc, match_r, jacc_r
    return pd.DataFrame(rows)


# ============================================================================================== projection
def projection(emb_tr, obs_tr, emb_te, obs_te, seed=PROJ_SEED, common_only=False):
    """Section 8 of 02_Summary_across_holdouts_full.ipynb: one random profile per perturbation in each set, the same
    number from both sets, 2-D UMAP of scGPT_FT (cosine, 15 neighbours), t-SNE if UMAP is unavailable.
    common_only (cell line, dose): only perturbations profiled in both sets, so the two sets differ by cell line or
    dose and not by perturbation."""
    def one_per_pert(pert_id):
        s = pd.Series(pert_id)
        return s.groupby(s, sort=False).sample(n=1, random_state=seed).index.to_numpy()

    pid_tr, pid_te = obs_tr.pert_id.astype(str).to_numpy(), obs_te.pert_id.astype(str).to_numpy()
    if common_only:
        common = np.intersect1d(pid_tr, pid_te)
        keep_tr, keep_te = np.isin(pid_tr, common), np.isin(pid_te, common)
        emb_tr, pid_tr = emb_tr[keep_tr], pid_tr[keep_tr]
        emb_te, pid_te = emb_te[keep_te], pid_te[keep_te]
        log(f"  projection: {len(common):,} perturbations profiled in both sets")
    s_tr = one_per_pert(pid_tr)
    s_te = one_per_pert(pid_te)
    rng = np.random.default_rng(seed)
    n = min(len(s_tr), len(s_te))
    s_tr = s_tr[np.sort(rng.choice(len(s_tr), n, replace=False))]
    s_te = s_te[np.sort(rng.choice(len(s_te), n, replace=False))]
    X = np.vstack([emb_tr[s_tr], emb_te[s_te]])
    is_train = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    log(f"  projection: {n:,} training + {n:,} held-out perturbations")

    emb2d, method = None, None
    try:
        import anndata
        import scanpy as sc
        ad = anndata.AnnData(X)
        ad.obsm["X_rep"] = X
        sc.pp.neighbors(ad, use_rep="X_rep", n_neighbors=15, metric="cosine")
        sc.tl.umap(ad, random_state=seed)
        emb2d, method = np.asarray(ad.obsm["X_umap"]), "UMAP"
    except Exception as exc:
        log(f"  UMAP unavailable ({type(exc).__name__}: {exc}), using t-SNE")
    if emb2d is None:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        xp = PCA(n_components=50, random_state=seed).fit_transform(X)
        emb2d = TSNE(n_components=2, metric="cosine", init="pca", perplexity=30,
                     random_state=seed).fit_transform(xp)
        method = "t-SNE"
    return {"coords": emb2d.astype(np.float32), "is_train": is_train, "method": method,
            "pert_id": np.r_[pid_tr[s_tr], pid_te[s_te]].astype(str), "common_perturbations": np.bool_(common_only)}


# ==================================================================================================== main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--holdout", required=True, choices=list(CV_DIRS) + ["nocv"])
    p.add_argument("--fold", type=int, default=None, help="fold to analyse (not used with nocv)")
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS),
                   help="tables to compute (default: all that apply to this hold-out)")
    p.add_argument("--projection-fold", type=int, default=0, help="fold whose embeddings are projected")
    p.add_argument("--overwrite", action="store_true", help="recompute tables that already exist")
    p.add_argument("--cv-root", default=str(OOD_DIR / "Training_logs"))
    p.add_argument("--out-root", default=str(OOD_DIR / "Results"))
    p.add_argument("--adata-path", default=str(LEVEL3 / "LINCS_2020_adata.h5ad"), help="level-3 GEx")
    p.add_argument("--ft-path", default=str(LEVEL3 / "LINCS_2020_adata_scGPT_FT.h5ad"),
                   help="full-LINCS embeddings (nocv)")
    p.add_argument("--split-dir", default="../01_Fine_Tuning/Results/full",
                   help="the full-LINCS run with train_sig_id.pkl / valid_sig_id.pkl (nocv)")
    p.add_argument("--moa-map", default=str(ROOT / "Data/Intermediate_files/pert_id2moa.pkl"))
    p.add_argument("--cmp-info", default=str(ROOT / "Data/Metadata/compoundinfo_beta.txt"))
    p.add_argument("--cc-root", default="../Data/ChemicalChecker/full")
    p.add_argument("--go-map", default=str(ROOT / "Data/Intermediate_files/pert2go.pkl"), help="cmap_name -> GO terms")
    p.add_argument("--pathway-dir", default=str(ROOT / "Data/Intermediate_files"),
                   help="folder with gene2corum.pkl, gene2reactome.pkl, gene2kegg.pkl")
    args = p.parse_args(argv)
    if args.holdout != "nocv" and args.fold is None:
        p.error("--fold is required for a cross-validation hold-out")
    return args


def main(argv=None):
    args = parse_args(argv)
    nocv = args.holdout == "nocv"
    if nocv:
        out_dir = Path(args.out_root) / RESULT_DIRS["nocv"]
        files = NOCV_FILES
    else:
        out_dir = Path(args.out_root) / RESULT_DIRS[args.holdout] / f"fold_{args.fold}"
        files = FOLD_FILES
    out_dir.mkdir(parents=True, exist_ok=True)

    applies = {"cross": nocv or args.holdout in SAME_PERT_ACROSS,
               "projection": (not nocv) and args.holdout in PROJECTED and args.fold == args.projection_fold,
               "gene": nocv or args.holdout in GENE_HOLDOUTS,
               "pathway": nocv or args.holdout in PATHWAY_HOLDOUTS,
               **{part: not nocv for part in TRAIN_PARTS}}
    def needed(part):
        path = out_dir / files[part]
        if args.overwrite or not path.exists():
            return True
        if part == "projection" and args.holdout in PROJECT_COMMON:
            with np.load(path) as z:                     # made before the common-perturbation version: redo
                return "common_perturbations" not in z.files
        return False

    todo = [part for part in args.parts if applies.get(part, True) and needed(part)]
    log(f"hold-out {args.holdout}" + ("" if nocv else f", fold {args.fold}") + f" -> {out_dir}")
    log(f"to compute: {todo if todo else 'nothing (all tables exist)'}")
    if not todo:
        return

    moa_map = pickle.load(open(args.moa_map, "rb"))
    gex = LincsGEx(args.adata_path)
    timings = {}

    if nocv:
        reps_all, obs_all, info = load_full_model(args, gex)
        is_tr, is_va = (obs_all.split == "train").to_numpy(), (obs_all.split == "val").to_numpy()
        head = {}
        query = (reps_all, obs_all)
        test_name = "all"
    else:
        (reps_tr, obs_tr), (reps_te, obs_te), test_name, info = load_fold(args, gex)
        head = {"fold": args.fold}
        query = (reps_te, obs_te)
    exclude_own = nocv or args.holdout in SAME_PERT_ACROSS
    if not nocv:
        info["holdout"], info["fold"], info["test_split"] = args.holdout, args.fold, test_name

    for part in todo:
        t0 = time.time()
        log(f"=== {part}")
        path = out_dir / files[part]
        if part == "within":
            table = within_set_table(*query, head if nocv else {**head, "split": test_name})
        elif part == "within_train":
            table = within_set_table(reps_tr, obs_tr, {**head, "split": "train"})
        elif part == "moa_hit_train":
            table = moa_recovery_table(reps_tr, obs_tr, reps_tr, obs_tr, moa_map, exclude_own=True,
                                       perm_seed=SEED + args.fold * 100,
                                       head={**head, "annotation": "moa", "query_split": "train"})
        elif part == "gene":
            if nocv:
                table = gene_table(reps_all, obs_all, reps_all, obs_all, head, self_ref=True)
            else:
                table = gene_table(reps_te, obs_te, reps_tr, obs_tr, head, query_split=test_name)
        elif part == "pathway":
            maps = load_pathway_maps(args)
            if nocv:
                table = pathway_table(reps_all, obs_all, reps_all, obs_all, maps, exclude_own=True, perm_base=SEED,
                                      head=head, self_ref=True)
            else:
                table = pathway_table(reps_te, obs_te, reps_tr, obs_tr, maps, exclude_own=exclude_own,
                                      perm_base=SEED + args.fold * 100, head=head, query_split=test_name)
        elif part == "cross":
            if nocv:
                obs_va, obs_tr_ = obs_all[is_va].reset_index(drop=True), obs_all[is_tr].reset_index(drop=True)
                table = cross_set_table({r: m[is_va] for r, m in reps_all.items()}, obs_va,
                                        {r: m[is_tr] for r, m in reps_all.items()}, obs_tr_, head, "n_val_profiles")
            else:
                table = cross_set_table(reps_te, obs_te, reps_tr, obs_tr, head, "n_test_profiles")
        elif part == "moa_hit":
            if nocv:
                table = moa_recovery_table(reps_all, obs_all, reps_all, obs_all, moa_map, exclude_own=True,
                                           perm_seed=SEED, head={"annotation": "moa"})
            else:
                table = moa_recovery_table(reps_te, obs_te, reps_tr, obs_tr, moa_map, exclude_own=exclude_own,
                                           perm_seed=SEED + args.fold * 100,
                                           head={**head, "annotation": "moa", "query_split": test_name})
        elif part in ("chem", "cc"):
            cmp_info = pd.read_csv(args.cmp_info, sep="\t")
            sets, arm = ((reps_all, obs_all) if nocv else (reps_te, obs_te, reps_tr, obs_tr)), test_name
            if part.startswith("chem"):
                table = chemistry_table(Fingerprints(cmp_info), sets, arm, head)
            else:
                ci = cmp_info.dropna(subset=["inchi_key"])
                ci = ci[ci["inchi_key"] != "restricted"]
                pert2inchi = dict(zip(ci["pert_id"].astype(str), ci["inchi_key"]))
                lincs_ik = np.array(sorted(set(pert2inchi.values())))
                cc_data = {sp: load_cc_space(args.cc_root, sp, lincs_ik) for sp in CC_SPACES}
                for sp, (key2row, sig) in cc_data.items():
                    log(f"  CC {sp}: {len(key2row):,} LINCS compounds with a signature, dim {sig.shape[1]}")
                table = cc_table(cc_data, pert2inchi, sets, arm, head)
        elif part == "projection":
            proj = projection(reps_tr["scGPT_FT"], obs_tr, reps_te["scGPT_FT"], obs_te,
                              common_only=args.holdout in PROJECT_COMMON)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez_compressed(tmp, **proj)
            os.replace(tmp, path)
            log(f"wrote {path} ({proj['method']})")
            timings[part] = round(time.time() - t0)
            continue
        write_csv(table, path)
        timings[part] = round(time.time() - t0)

    info_path = out_dir / "analysis_info.json"
    previous = json.loads(info_path.read_text()) if info_path.exists() else {}
    previous.update({"sets": info, "timings_s": {**previous.get("timings_s", {}), **timings},
                     "settings": {"representations": REPRESENTATIONS, "k_values": K_VALUES,
                                  "ann_k_distinct": ANN_K_DISTINCT, "seed": SEED,
                                  "top_percent": TOP_PERCENT, "n_chem_seeds": N_CHEM_SEEDS, "gene_seeds": GENE_SEEDS,
                                  "gene_negative_ratio": GENE_NEGATIVE_RATIO, "gene_negative_seed": GENE_NEGATIVE_SEED,
                                  "compound_only": (not nocv) and args.holdout in COMPOUND_ONLY,
                                  "exclude_own_pert_id": exclude_own}})
    info_path.write_text(json.dumps(previous, indent=2, default=str))
    log("done")


if __name__ == "__main__":
    main()
