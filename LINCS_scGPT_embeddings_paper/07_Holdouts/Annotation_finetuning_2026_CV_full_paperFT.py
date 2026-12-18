# =============================================================================
# Cross-validation fine-tuning of scGPT on the full LINCS dataset, one script for the
# five hold-outs:
#   --holdout profile     stratified k-fold over profiles (by pert_id)
#   --holdout pert_id     whole perturbations held out (grouped k-fold)
#   --holdout scaffold    whole Bemis-Murcko scaffolds held out (compounds only; needs RDKit)
#   --holdout cell_line   whole cell lines held out (the 10 most-profiled, one per fold)
#   --holdout dose        whole compound dose values held out (balanced by profiles)
#
# Training is the fine-tuning of 01_Fine_Tuning/finetune_scgpt_full_lincs.py on the fold's
# training pool, with one class per training perturbation, the validation profiles drawn
# inside that pool (--val-frac) and the epoch of lowest validation loss kept. The fold's
# model then embeds the profiles as 02_Obtain_Embeddings/obtain_embeddings.py does.
#
# Outputs, under <output-dir>: cv_folds_<tag>.csv.gz with its .meta.json and _summary.csv,
# and one fold_<k>/ per fold holding a drop-in model directory (best_model.pt, args.json,
# vocab.json), the fold's split table and label map, the fixed training order,
# train_curve.csv, run.log, metrics_fold<k>.json and the embeddings of each split.
#
#   python Annotation_finetuning_2026_CV_full_paperFT.py --holdout pert_id --output-dir OUT --make-splits-only
#   python Annotation_finetuning_2026_CV_full_paperFT.py --holdout pert_id --output-dir OUT --fold 0
#
# Acknowledgment and Credit: the fine-tuning core is adapted from the scGPT tutorial
# pipeline of the Bo Wang Lab (https://github.com/bowang-lab/scGPT,
# Tutorial_Annotation.ipynb); Cui H. et al., Nature Methods (2024).
# =============================================================================

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
import scanpy as sc
from anndata import AnnData

# RDKit is only needed to build the scaffold fold table. scGPT + torch are only needed for training.
RDKIT_IMPORT_ERROR: Optional[Exception] = None
try:
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")  # silence per-molecule parsing warnings
    RDKIT_AVAILABLE = True
except Exception as exc:
    RDKIT_AVAILABLE = False
    RDKIT_IMPORT_ERROR = exc

SCGPT_IMPORT_ERROR: Optional[Exception] = None
try:
    import torch
    import wandb
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    sys.path.insert(0, "../")
    import scgpt as scg
    from scgpt.model import TransformerModel
    from scgpt.tokenizer import random_mask_value, tokenize_and_pad_batch
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.preprocess import Preprocessor
    from scgpt.utils import set_seed

    SCGPT_AVAILABLE = True
except Exception as exc:
    SCGPT_AVAILABLE = False
    SCGPT_IMPORT_ERROR = exc

DEFAULT_ADATA = "../Data/LINCS_2020_adata.h5ad"
DEFAULT_PRETRAINED = "../01_Fine_Tuning/Models/scGPT_human/"
DEFAULT_CMP_INFO = "../Data/Metadata/compoundinfo_beta.txt"
CONTROL_PREFIX = "ctl"
COMPOUND_PERT_TYPE = "trt_cp"
HOLDOUTS = ("profile", "pert_id", "scaffold", "cell_line", "dose")
FULL_EPOCHS = 20           # as the full-data run


def test_split_name(holdout: str) -> str:
    return "test" if holdout == "profile" else "test_ood"


# =============================================================================
# 0. Command line interface
# =============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-validation fine-tuning of scGPT on full LINCS")
    mode = p.add_argument_group("mode")
    mode.add_argument("--holdout", required=True, choices=HOLDOUTS)
    mode.add_argument("--make-splits-only", action="store_true",
                      help="Only build (and cache) the fold table, then exit. No GPU needed.")
    mode.add_argument("--embed-only", action="store_true",
                      help="Only (re)write the embeddings of a fold whose training has finished.")

    data = p.add_argument_group("data and paths")
    data.add_argument("--adata-path", default=DEFAULT_ADATA, help="Level-3 LINCS AnnData (full dataset).")
    data.add_argument("--output-dir", required=True, help="Root directory of this CV experiment.")
    data.add_argument("--pretrained-model-dir", default=DEFAULT_PRETRAINED)
    data.add_argument("--cmp-info-path", default=DEFAULT_CMP_INFO, help="Compound SMILES (scaffold hold-out).")
    data.add_argument("--gene-col", default="gene_name")

    # --- fold assignment
    split = p.add_argument_group("fold assignment")
    split.add_argument("--fold", type=int, default=None, help="Fold to hold out (0-based). Required for training.")
    split.add_argument("--n-folds", type=int, default=5, help="profile / pert_id / scaffold / dose hold-outs.")
    split.add_argument("--label-col", default="pert_id", help="Classification target (and profile stratification).")
    split.add_argument("--min-profiles-per-label", type=int, default=2,
                       help="profile hold-out: labels with fewer profiles are never held out.")
    split.add_argument("--min-profiles-per-group", type=int, default=1, help="Groups with fewer profiles are never held out.")
    split.add_argument("--exclude-pert-types", default="",
                       help=("pert_id / scaffold / dose: extra perturbation types never held out; cell_line: types "
                             "dropped from the held-out cell lines (ctl_* types always are)."))
    split.add_argument("--smiles-col", default="canonical_smiles", help="scaffold hold-out")
    split.add_argument("--include-chirality", action="store_true", help="scaffold hold-out")
    split.add_argument("--dose-col", default="nearest_dose", help="dose hold-out")
    split.add_argument("--holdout-mode", default="core", choices=["core", "random-frac"], help="cell_line hold-out")
    split.add_argument("--n-core-cell-lines", type=int, default=10, help="cell_line hold-out")
    split.add_argument("--core-cell-lines", default="", help="cell_line hold-out: explicit comma-separated list")
    split.add_argument("--cell-lines-per-fold", type=int, default=1, help="cell_line hold-out ('core' mode)")
    split.add_argument("--random-holdout-frac", type=float, default=0.2, help="cell_line hold-out ('random-frac' mode)")
    split.add_argument("--val-frac", type=float, default=0.05,
                       help="Validation fraction of the training pool (>= 2 training profiles kept per class).")
    split.add_argument("--split-seed", type=int, default=0, help="Seed of the fold assignment (same for every fold).")

    # --- training
    train = p.add_argument_group("training")
    train.add_argument("--seed", type=int, default=0, help="set_seed() and the one-off training order (0 in the full-data run).")
    train.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--resume", action="store_true",
                       help="Continue from fold_<k>/last.pt if a previous job stopped (same epochs, same state).")

    ev = p.add_argument_group("embedding export")
    ev.add_argument("--emb-batch-size", type=int, default=64, help="embed_data batch size (64 in the full-data run)")
    ev.add_argument("--emb-chunk-size", type=int, default=200_000, help="profiles read and embedded at a time")
    ev.add_argument("--no-save-embeddings", action="store_true")

    log = p.add_argument_group("logging")
    log.add_argument("--wandb-project", default=None, help="default: LINCS-scGPT_CV_<holdout>_full_paperFT")
    log.add_argument("--wandb-mode", default="offline", choices=["online", "offline", "disabled"])
    log.add_argument("--wandb-dir", default=None, help="default: <output-dir>/wandb")
    log.add_argument("--dataset-name", default="LINCS_full")

    args = p.parse_args(argv)
    if not args.make_splits_only and args.fold is None:
        p.error("--fold is required for a training run.")
    if args.fold is not None and args.fold < 0:
        p.error("--fold must be >= 0.")
    if args.emb_chunk_size % args.emb_batch_size:
        p.error("--emb-chunk-size must be a multiple of --emb-batch-size (same batches as one pass).")
    return args


# =============================================================================
# 1. Fold assignment
# =============================================================================
# --- 1a. profile hold-out
def stratified_profile_kfold(
    labels: np.ndarray,
    n_folds: int,
    seed: int,
    min_profiles_per_label: int,
) -> np.ndarray:
    """
    Assign every profile to one of `n_folds` folds, at random, stratified by
    `labels`. Labels with fewer than `min_profiles_per_label` profiles cannot
    be stratified (StratifiedKFold requires n_splits <= smallest class size)
    and are excluded from the holdout, i.e. always kept in training (fold -1).
    """
    label_counts = pd.Series(labels).value_counts()
    eligible_labels = set(label_counts[label_counts >= max(n_folds, min_profiles_per_label)].index)
    eligible_mask = np.array([lab in eligible_labels for lab in labels])

    fold = np.full(len(labels), -1, dtype=int)
    eligible_idx = np.flatnonzero(eligible_mask)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test_pos) in enumerate(skf.split(eligible_idx, labels[eligible_idx])):
        fold[eligible_idx[test_pos]] = k
    return fold


# --- 1b. perturbation hold-out
def pert_group_table(
    obs: pd.DataFrame,
    group_col: str,
    label_col: str,
    exclude_types: Sequence[str],
    min_profiles: int,
) -> pd.DataFrame:
    """One row per perturbation group, with what is needed to assign it to a fold."""
    work = pd.DataFrame(
        {
            "group": obs[group_col].astype(str).values,
            "label": obs[label_col].astype(str).values,
            "pert_type": obs["pert_type"].astype(str).values,
        }
    )
    grouped = work.groupby("group", sort=True)
    table = pd.DataFrame(
        {
            "n_profiles": grouped.size(),
            "n_labels": grouped["label"].nunique(),
            "pert_type": grouped["pert_type"].first(),
        }
    ).reset_index()

    table["has_control_profiles"] = (
        table["pert_type"].str.startswith(CONTROL_PREFIX)
    )

    exclude_types = set(exclude_types)
    table["eligible"] = (
        (~table["has_control_profiles"])
        & (~table["pert_type"].isin(exclude_types))
        & (table["n_profiles"] >= min_profiles)
    )
    return table


def random_group_kfold(table: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """
    Assign groups to folds, at random (pert_id and scaffold hold-outs).

    The eligible groups are shuffled once and dealt into `n_folds` blocks of
    equal size. Ineligible groups get fold = -1 and always stay in training.

    No stratification.
    """
    table = table.copy()
    eligible = table.loc[table["eligible"], "group"].values
    if len(eligible) < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} nonempty folds from "
            f"{len(eligible)} eligible groups."
        )

    shuffled = np.random.default_rng(seed).permutation(eligible)
    assignment = {}
    for fold, chunk in enumerate(np.array_split(shuffled, n_folds)):  # divide the array into n_folds chunks of equal size.
        for group in chunk:
            assignment[group] = fold

    table["fold"] = table["group"].map(assignment).fillna(-1).astype(int)
    return table


# --- 1c. scaffold hold-out
def compute_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """
    Standard Bemis-Murcko scaffold of a single SMILES string (rings + linkers,
    side chains stripped; achiral unless include_chirality=True).

    Returns "" for anything that is missing, malformed, or that RDKit cannot
    parse -- such perturbations are treated as ineligible for holdout.
    """
    if not isinstance(smiles, str) or not smiles.strip() or smiles.strip().lower() == "nan":
        return ""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        return ""


def load_pert_to_scaffold(
    cmp_info_path: str,
    smiles_col: str,
    include_chirality: bool,
) -> Dict[str, str]:
    """pert_id -> scaffold SMILES ("" if unresolvable), read once from compoundinfo_beta.txt."""
    if not RDKIT_AVAILABLE:
        raise ImportError(f"RDKit could not be imported: {RDKIT_IMPORT_ERROR}")
    cmp_info = pd.read_csv(cmp_info_path, sep="\t", dtype=str)
    if "pert_id" not in cmp_info.columns or smiles_col not in cmp_info.columns:
        raise ValueError(
            f"{cmp_info_path} must contain a 'pert_id' column and a '{smiles_col}' column, "
            f"found: {cmp_info.columns.tolist()}"
        )
    scaffolds = cmp_info[smiles_col].map(lambda s: compute_scaffold(s, include_chirality))
    return dict(zip(cmp_info["pert_id"].astype(str), scaffolds))


def drop_unresolved_compounds(
    obs: pd.DataFrame,
    group_col: str,
    pert_to_scaffold: Dict[str, str],
) -> "np.ndarray":
    """
    Boolean keep-mask over `obs`: True for every profile EXCEPT trt_cp
    profiles whose perturbation has no resolvable scaffold (dropped from the
    run in every fold, to avoid leaking scaffold signal into training).
    """
    perts = obs[group_col].astype(str).values
    pert_type = obs["pert_type"].astype(str).values
    has_scaffold = np.array([bool(pert_to_scaffold.get(p, "")) for p in perts])
    is_compound = pert_type == COMPOUND_PERT_TYPE
    return ~(is_compound & ~has_scaffold)


def scaffold_group_table(
    obs: pd.DataFrame,
    group_col: str,
    label_col: str,
    pert_to_scaffold: Dict[str, str],
    exclude_types: Sequence[str],
    min_profiles: int,
) -> pd.DataFrame:
    """
    One row per SCAFFOLD, with what is needed to assign it to a fold.

    Assumes `obs` has already been filtered with `drop_unresolved_compounds`,
    so every remaining trt_cp profile has a non-empty scaffold.
    """
    perts = obs[group_col].astype(str).values
    work = pd.DataFrame(
        {
            "pert": perts,
            "label": obs[label_col].astype(str).values,
            "pert_type": obs["pert_type"].astype(str).values,
            "scaffold": [pert_to_scaffold.get(p, "") for p in perts],
        }
    )

    grouped = work.groupby("scaffold", sort=True)
    table = pd.DataFrame(
        {
            "n_profiles": grouped.size(),
            "n_labels": grouped["label"].nunique(),
            "n_perts": grouped["pert"].nunique(),
        }
    ).reset_index().rename(columns={"scaffold": "group"})

    is_compound_type = work.groupby("scaffold")["pert_type"].apply(
        lambda s: bool((s == COMPOUND_PERT_TYPE).all())
    )
    table["all_compound_type"] = table["group"].map(is_compound_type).fillna(False)

    exclude_types = set(exclude_types) | {
        t for t in work["pert_type"].unique() if str(t).startswith(CONTROL_PREFIX)
    }
    has_excluded_type = work.groupby("scaffold")["pert_type"].apply(lambda s: s.isin(exclude_types).any())
    table["has_excluded_type"] = table["group"].map(has_excluded_type).fillna(False)

    table["eligible"] = (
        (table["group"] != "")
        & table["all_compound_type"]
        & (~table["has_excluded_type"])
        & (table["n_profiles"] >= min_profiles)
    )
    return table


# --- 1d. cell-line hold-out
def cell_group_table(
    obs: pd.DataFrame,
    group_col: str,
    label_col: str,
    exclude_types: Sequence[str],
    min_profiles: int,
) -> pd.DataFrame:
    """One row per cell line, with what is needed to assign it to a fold."""
    work = pd.DataFrame(
        {
            "group": obs[group_col].astype(str).values,
            "label": obs[label_col].astype(str).values,
            "pert_type": obs["pert_type"].astype(str).values,
        }
    )
    grouped = work.groupby("group", sort=True)
    table = pd.DataFrame(
        {
            "n_profiles": grouped.size(),
            "n_labels": grouped["label"].nunique(),
        }
    ).reset_index()

    exclude_types = set(exclude_types) | {
        t for t in work["pert_type"].unique() if str(t).startswith(CONTROL_PREFIX)
    }
    non_control = work[~work["pert_type"].isin(exclude_types)]
    n_eligible_profiles = non_control.groupby("group").size()
    table["n_eligible_profiles"] = table["group"].map(n_eligible_profiles).fillna(0).astype(int)
    table["eligible"] = table["n_eligible_profiles"] >= min_profiles
    return table


def select_core_cell_lines(
    table: pd.DataFrame,
    n_core: int,
    explicit: Sequence[str],
) -> List[str]:
    """
    The cell lines eligible to be held out: the explicit list passed by the user, or the `n_core` most profiled
    (by number of non-control, eligible profiles).
    """
    if explicit:
        missing = set(explicit) - set(table["group"])
        if missing:
            raise ValueError(f"--core-cell-lines contains unknown cell line(s): {sorted(missing)}")
        core = list(explicit)
    else:
        ranked = table.sort_values("n_eligible_profiles", ascending=False)
        ranked = ranked[ranked["eligible"]]
        core = ranked["group"].head(n_core).tolist()
    return core


def cellline_kfold(
    table: pd.DataFrame,
    core_cell_lines: Sequence[str],
    cell_lines_per_fold: int,
    seed: int,
) -> Tuple[pd.DataFrame, int]:
    """
    Deal the core cell lines into folds of `cell_lines_per_fold` each.
    """
    table = table.copy()
    table["fold"] = -1

    core = list(np.random.default_rng(seed).permutation(core_cell_lines))
    n_folds = math.ceil(len(core) / cell_lines_per_fold)
    assignment = {}
    for fold in range(n_folds):
        chunk = core[fold * cell_lines_per_fold: (fold + 1) * cell_lines_per_fold]
        for cell_line in chunk:
            assignment[cell_line] = fold

    table["fold"] = table["group"].map(assignment).fillna(-1).astype(int)
    return table, n_folds


def random_frac_holdout(
    table: pd.DataFrame,
    core_cell_lines: Sequence[str],
    frac: float,
    seed: int,
) -> pd.DataFrame:
    """
    Hold out a single random `frac` of the NON-core cell lines, all at once.
    """
    if not (0.0 < frac < 1.0):
        raise ValueError(f"--random-holdout-frac must be in (0, 1), got {frac}.")

    table = table.copy()
    table["fold"] = -1

    pool = table.loc[table["eligible"] & (~table["group"].isin(core_cell_lines)), "group"].values
    if len(pool) == 0:
        raise ValueError("No non-core eligible cell line left for --holdout-mode random-frac.")

    shuffled = np.random.default_rng(seed).permutation(pool)
    n_held_out = max(1, int(round(frac * len(pool))))
    held_out = shuffled[:n_held_out]

    table.loc[table["group"].isin(held_out), "fold"] = 0
    return table


# --- 1e. dose hold-out
def dose_group_key(dose_series: pd.Series, is_compound: np.ndarray) -> np.ndarray:
    """
    Numeric dose -> group key string.
    `is_compound` forces every non-trt_cp profile to "" regardless of its raw dose value
    """
    numeric = pd.to_numeric(dose_series, errors="coerce")
    invalid = ~np.isfinite(numeric) | (numeric <= 0)
    key = np.where(invalid, "", numeric.astype(str))
    return np.where(is_compound, key, "")


def dose_group_table(
    obs: pd.DataFrame,
    dose_col: str,
    label_col: str,
    exclude_types: Sequence[str],
    min_profiles: int,
) -> pd.DataFrame:
    """
    One row per DOSE VALUE, with what is needed to assign it to a fold.
    """
    pert_type = obs["pert_type"].astype(str).values
    is_compound = pert_type == COMPOUND_PERT_TYPE
    perts_dose = dose_group_key(obs[dose_col], is_compound)
    work = pd.DataFrame(
        {
            "label": obs[label_col].astype(str).values,
            "pert_type": pert_type,
            "dose": perts_dose,
        }
    )

    grouped = work.groupby("dose", sort=True)
    table = pd.DataFrame(
        {
            "n_profiles": grouped.size(),
            "n_labels": grouped["label"].nunique(),
        }
    ).reset_index().rename(columns={"dose": "group"})

    # safety check.
    is_compound_type = work.groupby("dose")["pert_type"].apply(
        lambda s: bool((s == COMPOUND_PERT_TYPE).all())
    )
    table["all_compound_type"] = table["group"].map(is_compound_type).fillna(False)

    exclude_types = set(exclude_types) | {
        t for t in work["pert_type"].unique() if str(t).startswith(CONTROL_PREFIX)
    }
    has_excluded_type = work.groupby("dose")["pert_type"].apply(lambda s: s.isin(exclude_types).any())
    table["has_excluded_type"] = table["group"].map(has_excluded_type).fillna(False)

    table["eligible"] = (
        (table["group"] != "")
        & table["all_compound_type"]
        & (~table["has_excluded_type"])
        & (table["n_profiles"] >= min_profiles)
    )
    return table


def greedy_balanced_group_kfold(table: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """
    Assign dose groups to folds using greedy bin-packing BY PROFILE COUNT: sort eligible dose values by profile
    count, largest first, and always place the next value into whichever fold currently holds the fewest profiles.
    No dose value is ever split across folds.
    """
    table = table.copy()
    eligible = table[table["eligible"]].copy()
    if len(eligible) < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} nonempty folds from "
            f"{len(eligible)} eligible dose groups."
        )

    rng = np.random.default_rng(seed)
    eligible = eligible.iloc[rng.permutation(len(eligible))]  # random tiebreak order
    eligible = eligible.sort_values("n_profiles", ascending=False, kind="mergesort")  # stable: keeps the tiebreak

    fold_totals = [0] * n_folds
    assignment: Dict[str, int] = {}
    for _, row in eligible.iterrows():
        lightest_fold = int(np.argmin(fold_totals))
        assignment[row["group"]] = lightest_fold
        fold_totals[lightest_fold] += int(row["n_profiles"])

    table["fold"] = table["group"].map(assignment).fillna(-1).astype(int)
    return table


def drop_dose_ineligible(obs: pd.DataFrame, dose_col: str) -> np.ndarray:
    """
    Boolean keep-mask over `obs`: False for trt_cp profiles with no resolvable dose (their true concentration could
    equal a held-out dose), True for everything else.
    """
    pert_type = obs["pert_type"].astype(str).values
    is_compound = pert_type == COMPOUND_PERT_TYPE
    numeric_dose = pd.to_numeric(obs[dose_col], errors="coerce")
    unresolvable = (~np.isfinite(numeric_dose) | (numeric_dose <= 0)).values
    unresolved_compound = is_compound & unresolvable
    return ~unresolved_compound


# --- 1f. one fold table for every hold-out: a row per profile
def exclude_types_of(args) -> List[str]:
    return [t.strip() for t in args.exclude_pert_types.split(",") if t.strip()]


def split_tag(args) -> str:
    if args.holdout == "profile":
        return f"profile_{args.label_col}_k{args.n_folds}_seed{args.split_seed}"
    if args.holdout == "pert_id":
        return f"pert_id_k{args.n_folds}_seed{args.split_seed}"
    if args.holdout == "scaffold":
        return f"scaffold_{'chiral' if args.include_chirality else 'achiral'}_k{args.n_folds}_seed{args.split_seed}"
    if args.holdout == "cell_line":
        if args.holdout_mode == "random-frac":
            return f"cell_iname_randomfrac{args.random_holdout_frac}_seed{args.split_seed}"
        return f"cell_iname_core{args.n_core_cell_lines}_per{args.cell_lines_per_fold}_seed{args.split_seed}"
    return f"dose_k{args.n_folds}_seed{args.split_seed}"


def fold_table_paths(args) -> Tuple[Path, Path, Path]:
    out = Path(args.output_dir)
    tag = split_tag(args)
    return out / f"cv_folds_{tag}.csv.gz", out / f"cv_folds_{tag}.meta.json", out / f"cv_folds_{tag}_summary.csv"


def split_fingerprint(args, obs: pd.DataFrame) -> Dict[str, object]:
    """Everything that determines the fold table; checked before a cached table is used."""
    cols = ["pert_id", "pert_type", "cell_iname", args.dose_col]
    keys = {"profile": ["n_folds", "label_col", "min_profiles_per_label"],
            "pert_id": ["n_folds", "label_col", "min_profiles_per_group", "exclude_pert_types"],
            "scaffold": ["n_folds", "label_col", "min_profiles_per_group", "exclude_pert_types", "smiles_col",
                         "include_chirality"],
            "cell_line": ["label_col", "min_profiles_per_group", "exclude_pert_types", "holdout_mode",
                          "n_core_cell_lines", "core_cell_lines", "cell_lines_per_fold", "random_holdout_frac"],
            "dose": ["n_folds", "label_col", "min_profiles_per_group", "exclude_pert_types", "dose_col"]}[args.holdout]
    fp: Dict[str, object] = {k: getattr(args, k) for k in ["holdout", "split_seed"] + keys}
    # the data are identified by their content, not by their path (a symlinked or bind-mounted copy is the same file)
    fp["n_obs"] = int(len(obs))
    fp["obs_signature"] = str(int(pd.util.hash_pandas_object(
        obs[[c for c in cols if c in obs]].astype(str).assign(sample_id=obs.index.astype(str)), index=False).sum()))
    if args.holdout == "scaffold":
        fp["cmp_info_md5"] = hashlib.md5(Path(args.cmp_info_path).read_bytes()).hexdigest()
    return fp


def build_fold_table(args, obs: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Per-profile fold table: sample_id, group (the held-out unit), fold (-1 = always training) and excluded (dropped
    from the run in every fold: scaffold / dose without a resolvable value). Also returns the
    per-group table and the number of folds.
    """
    n = len(obs)
    excluded = np.zeros(n, dtype=bool)
    sample_id = obs.index.astype(str).values
    if args.holdout == "profile":
        labels = obs[args.label_col].astype(str).values
        fold = stratified_profile_kfold(labels, args.n_folds, args.split_seed, args.min_profiles_per_label)
        groups = labels
        table = pd.DataFrame({"group": labels, "fold": fold}).groupby("group").agg(
            n_profiles=("fold", "size"), fold_max=("fold", "max")).reset_index()
        n_folds = args.n_folds
    elif args.holdout == "pert_id":
        table = pert_group_table(obs, "pert_id", args.label_col, exclude_types_of(args), args.min_profiles_per_group)
        table = random_group_kfold(table, args.n_folds, args.split_seed)
        groups = obs["pert_id"].astype(str).values
        fold = pd.Series(table["fold"].values, index=table["group"]).reindex(groups).fillna(-1).astype(int).values
        n_folds = args.n_folds
    elif args.holdout == "scaffold":
        pert_to_scaffold = load_pert_to_scaffold(args.cmp_info_path, args.smiles_col, args.include_chirality)
        keep = drop_unresolved_compounds(obs, "pert_id", pert_to_scaffold)
        excluded = ~keep
        kept = obs.loc[keep]
        table = scaffold_group_table(kept, "pert_id", args.label_col, pert_to_scaffold, exclude_types_of(args),
                                     args.min_profiles_per_group)
        table = random_group_kfold(table, args.n_folds, args.split_seed)
        groups = np.array([pert_to_scaffold.get(p, "") for p in obs["pert_id"].astype(str).values], dtype=object)
        groups[obs["pert_type"].astype(str).values != COMPOUND_PERT_TYPE] = ""
        fold = pd.Series(table["fold"].values, index=table["group"]).reindex(groups).fillna(-1).astype(int).values
        fold[excluded | (groups == "")] = -1
        n_folds = args.n_folds
    elif args.holdout == "cell_line":
        table = cell_group_table(obs, "cell_iname", args.label_col, exclude_types_of(args), args.min_profiles_per_group)
        explicit = [c.strip() for c in args.core_cell_lines.split(",") if c.strip()]
        core = select_core_cell_lines(table, args.n_core_cell_lines, explicit)
        if args.holdout_mode == "random-frac":
            table, n_folds = random_frac_holdout(table, core, args.random_holdout_frac, args.split_seed), 1
        else:
            table, n_folds = cellline_kfold(table, core, args.cell_lines_per_fold, args.split_seed)
        table["core"] = table["group"].isin(core)
        groups = obs["cell_iname"].astype(str).values
        fold = pd.Series(table["fold"].values, index=table["group"]).reindex(groups).fillna(-1).astype(int).values
    else:
        keep = drop_dose_ineligible(obs, args.dose_col)
        excluded = ~keep
        kept = obs.loc[keep]
        table = dose_group_table(kept, args.dose_col, args.label_col, exclude_types_of(args),
                                 args.min_profiles_per_group)
        table = greedy_balanced_group_kfold(table, args.n_folds, args.split_seed)
        groups = dose_group_key(obs[args.dose_col], obs["pert_type"].astype(str).values == COMPOUND_PERT_TYPE)
        fold = pd.Series(table["fold"].values, index=table["group"]).reindex(groups).fillna(-1).astype(int).values
        fold[excluded] = -1
        n_folds = args.n_folds
    profiles = pd.DataFrame({"sample_id": sample_id, "group": np.asarray(groups, dtype=str), "fold": fold,
                             "excluded": excluded})
    return profiles, table, n_folds


def summarise_folds(profiles: pd.DataFrame, obs: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    rows = []
    pert = obs["pert_id"].astype(str).values
    for fold in list(range(n_folds)) + [-1]:
        mask = (profiles["fold"].values == fold) & ~profiles["excluded"].values
        rows.append({"fold": fold if fold >= 0 else "always_train", "n_profiles": int(mask.sum()),
                     "n_groups": int(pd.unique(profiles["group"].values[mask]).size),
                     "n_pert_ids": int(pd.unique(pert[mask]).size)})
    rows.append({"fold": "excluded", "n_profiles": int(profiles["excluded"].sum()), "n_groups": None,
                 "n_pert_ids": int(pd.unique(pert[profiles["excluded"].values]).size)})
    return pd.DataFrame(rows)


def make_fold_table(args, obs: pd.DataFrame, allow_build: bool = True) -> Tuple[pd.DataFrame, int]:
    """Build the fold table, or load it when it exists and was built from the same data and settings."""
    table_path, meta_path, summary_path = fold_table_paths(args)
    fingerprint = split_fingerprint(args, obs)
    if table_path.exists():
        meta = json.loads(meta_path.read_text())
        mismatched = {k: (meta["fingerprint"].get(k), v) for k, v in fingerprint.items() if meta["fingerprint"].get(k) != v}
        if mismatched:
            raise ValueError(f"{table_path} was built from other data or settings: {mismatched}. "
                             "Use another --output-dir or delete the cached fold table.")
        profiles = pd.read_csv(table_path, dtype={"sample_id": str, "group": str}, keep_default_na=False)
        print(f"[split] loaded {table_path} (fingerprint verified)")
        return profiles, int(meta["n_folds"])
    if not allow_build:
        raise FileNotFoundError(f"{table_path} is missing: build it first with --make-splits-only, "
                                "so that every fold uses the same table.")
    profiles, groups, n_folds = build_fold_table(args, obs)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = table_path.with_name(table_path.name + f".tmp{os.getpid()}.csv.gz")
    profiles.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, table_path)       # atomic: concurrent jobs cannot read a partial file
    groups.to_csv(table_path.with_name(table_path.name.replace(".csv.gz", "_groups.csv")), index=False)
    summary = summarise_folds(profiles, obs, n_folds)
    summary.to_csv(summary_path, index=False)
    meta = {"fingerprint": fingerprint, "n_folds": n_folds, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "adata_path": str(args.adata_path), "cmp_info_path": str(args.cmp_info_path),
            "rdkit_version": rdkit.__version__ if RDKIT_AVAILABLE else None}
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    print(f"[split] wrote {table_path}\n{summary.to_string(index=False)}")
    return profiles, n_folds


# =============================================================================
# 2. Validation profiles inside the training pool
# =============================================================================
def split_train_val_within_groups(
    labels: np.ndarray,
    val_frac: float,
    seed: int,
    min_train_per_label: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Profile-level validation split that keeps every class in the training set.

    A profile can only go to validation if its label keeps at least
    `min_train_per_label` profiles in training, making sure no class disappears
    from the softmax. Randomly select from the candidates to go to validation,
    up to `val_frac` of the total profiles.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    boundaries = np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1  # identify where the label change
    candidates = []
    for chunk in np.split(order, boundaries):  # to see how many can go to validation and in which position they are
        spare = len(chunk) - min_train_per_label
        if spare > 0:
            candidates.append(rng.permutation(chunk)[:spare])
    candidates = np.concatenate(candidates) if candidates else np.array([], dtype=int)

    n_val = min(int(round(val_frac * len(labels))), len(candidates))
    val_idx = rng.choice(candidates, size=n_val, replace=False) if n_val > 0 else np.array([], dtype=int)  # randomly select from the candidates to go to validation
    val_mask = np.zeros(len(labels), dtype=bool)
    val_mask[val_idx] = True
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


def assign_fold(args, obs: pd.DataFrame, profiles: pd.DataFrame, fold: int) -> Dict[str, object]:
    """
    Train / validation / test / excluded profiles of one fold (positions in `obs`), with leakage checks.
    `obs` is the data after the filters (clipping, all-zero profiles removed).
    """
    table = profiles.set_index("sample_id")
    sid = obs.index.astype(str)
    if not sid.isin(table.index).all():
        raise ValueError("Profiles missing from the fold table: rebuild it from this dataset.")
    fold_of = table["fold"].reindex(sid).to_numpy(dtype=int)
    group = table["group"].reindex(sid).to_numpy(dtype=str)
    excluded = table["excluded"].reindex(sid).to_numpy(dtype=bool)
    pert_type = obs["pert_type"].astype(str).values
    labels = obs[args.label_col].astype(str).values

    test_mask = (fold_of == fold) & ~excluded
    dropped = excluded.copy()
    if args.holdout == "cell_line":
        # held-out cell lines: controls and excluded types are dropped from the run (not train, not test)
        is_control = np.char.startswith(pert_type.astype(str), CONTROL_PREFIX)
        is_excluded_type = np.isin(pert_type, exclude_types_of(args))
        in_held_out = fold_of == fold
        test_mask = in_held_out & ~is_control & ~is_excluded_type & ~excluded
        dropped |= in_held_out & ~test_mask
    train_pool_mask = ~test_mask & ~dropped
    if test_mask.sum() == 0:
        raise ValueError(f"Fold {fold} holds out no profile; check the fold table.")

    # leakage checks
    if args.holdout in ("pert_id", "scaffold"):
        assert not set(group[test_mask]) & set(group[train_pool_mask]), "held-out groups leak into training"
        assert not set(labels[test_mask]) & set(labels[train_pool_mask]), "held-out perturbations leak into training"
    elif args.holdout == "dose":
        shared = (set(group[test_mask]) & set(group[train_pool_mask])) - {""}
        assert not shared, "held-out dose values leak into training"
    elif args.holdout == "cell_line":
        assert not set(group[test_mask]) & set(group[train_pool_mask]), "held-out cell lines leak into training"

    train_pool_idx = np.flatnonzero(train_pool_mask)
    rel_train, rel_val = split_train_val_within_groups(labels[train_pool_idx], args.val_frac,
                                                       seed=args.split_seed + 1000 + fold)
    return {"train_idx": train_pool_idx[rel_train], "val_idx": train_pool_idx[rel_val],
            "test_idx": np.flatnonzero(test_mask), "dropped_idx": np.flatnonzero(dropped),
            "fold_of": fold_of, "group": group}


# =============================================================================
# 3. One fold: fine-tuning, then the embedding pipeline
# =============================================================================
def read_obs(adata_path: str) -> pd.DataFrame:
    return sc.read_h5ad(adata_path, backed="r").obs.copy()


def done_file_of(args) -> Path:
    return Path(args.output_dir) / f"fold_{args.fold}" / "training_summary.json"


def train_fold(args) -> None:
    fold = args.fold
    out_root = Path(args.output_dir)
    save_dir = out_root / f"fold_{fold}"
    save_dir.mkdir(parents=True, exist_ok=True)
    wandb_dir = Path(args.wandb_dir) if args.wandb_dir else out_root / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(wandb_dir)
    os.environ["KMP_WARNINGS"] = "off"
    warnings.filterwarnings("ignore")
    print(torch.cuda.is_available())

    # --- hyperparameters
    hyperparameter_defaults = dict(
        seed=args.seed,
        dataset_name=args.dataset_name,
        do_train=True,
        load_model=str(args.pretrained_model_dir),
        mask_ratio=0.0,
        epochs=args.epochs,
        n_bins=51,
        MVC=False,  # Masked value prediction for cell embedding
        ecs_thres=0.0,  # Elastic cell similarity objective, 0.0 to 1.0, 0.0 to disable
        dab_weight=0.0,
        lr=args.learning_rate,
        batch_size=args.batch_size,
        dropout=0.2,  # dropout probability
        schedule_ratio=0.9,  # ratio of epochs for learning rate schedule
        save_eval_interval=5,
        fast_transformer=True,
        pre_norm=False,
        amp=True,  # Automatic Mixed Precision
        include_zero_gene=False,
        freeze=False,
        DSBN=False,  # Domain-spec batchnorm
        # cross-validation
        cv_holdout=args.holdout, cv_fold=fold, cv_split_tag=split_tag(args), cv_val_frac=args.val_frac,
        train_order="permuted once (seed), DataLoader shuffle=False",
    )
    wandb.init(config=hyperparameter_defaults, project=args.wandb_project or f"LINCS-scGPT_CV_{args.holdout}_full_paperFT",
               name=f"{args.dataset_name}_{split_tag(args)}_fold{fold}", group=f"{args.dataset_name}_{split_tag(args)}",
               mode=args.wandb_mode, reinit=True, settings=wandb.Settings(start_method="fork"))
    config = wandb.config
    print(config)
    set_seed(config.seed)

    # settings for input and preprocessing
    pad_token = "<pad>"
    special_tokens = [pad_token, "<cls>", "<eoc>"]
    mask_ratio = config.mask_ratio
    include_zero_gene = config.include_zero_gene
    max_seq_len = 1000
    n_bins = config.n_bins
    input_style = "binned"
    CLS = True
    input_emb_style = "continuous"
    cell_emb_style = "cls"
    mvc_decoder_style = "inner product"
    lr = config.lr
    batch_size = config.batch_size
    eval_batch_size = config.batch_size
    epochs = config.epochs
    schedule_interval = 1
    dropout = config.dropout
    log_interval = 100
    mask_value = -1
    pad_value = -2
    n_input_bins = n_bins
    amp = bool(config.amp) and torch.cuda.is_available()

    logger = scg.logger
    scg.utils.add_file_handler(logger, save_dir / "run.log")
    logger.info(f"=== {args.holdout} hold-out, fold {fold} | {args.adata_path} | {epochs} epochs ===")

    # --- data
    adata_lincs = sc.read_h5ad(args.adata_path)
    adata_lincs.var.set_index(adata_lincs.var[args.gene_col], inplace=True)
    profiles, n_folds = make_fold_table(args, adata_lincs.obs, allow_build=False)   # checks the unfiltered data
    if fold >= n_folds:
        raise ValueError(f"--fold {fold} but the fold table has {n_folds} folds.")
    if adata_lincs.X.min() < 0:
        print(f"Clipping small negative values (min={adata_lincs.X.min()}) to zero.")
        adata_lincs.X = np.maximum(adata_lincs.X, 0)
    n_before = adata_lincs.n_obs
    adata_lincs = adata_lincs[np.asarray(adata_lincs.X.sum(axis=1)).ravel() > 0].copy()
    logger.info(f"{n_before - adata_lincs.n_obs} all-zero profiles removed; {adata_lincs.n_obs:,} remain")

    # --- this fold: held-out, validation and training profiles
    parts = assign_fold(args, adata_lincs.obs, profiles, fold)
    train_idx, val_idx, test_idx = parts["train_idx"], parts["val_idx"], parts["test_idx"]
    labels_str = adata_lincs.obs[args.label_col].astype(str).values
    if not set(labels_str[val_idx]) <= set(labels_str[train_idx]):
        raise ValueError("Some validation labels have no training profiles.")
    pert2label = {p: i for i, p in enumerate(sorted(set(labels_str[train_idx])))}   # training perturbations only
    num_types = len(pert2label)
    with open(save_dir / "label_map.json", "w") as fh:
        json.dump({"pert2label": pert2label, "label2pert": {v: k for k, v in pert2label.items()}}, fh)
    test_in_vocab = np.array([lab in pert2label for lab in labels_str[test_idx]], dtype=bool)

    obs = adata_lincs.obs
    test_name = test_split_name(args.holdout)
    split_col = np.full(adata_lincs.n_obs, "train", dtype=object)
    split_col[val_idx] = "val_id"
    split_col[test_idx] = test_name
    split_col[parts["dropped_idx"]] = "excluded"
    removed = profiles.loc[~profiles["sample_id"].isin(obs.index.astype(str))]       # all-zero profiles
    split_df = pd.concat([
        pd.DataFrame({"sample_id": obs.index.astype(str), "split": split_col, "fold_of_group": parts["fold_of"],
                      "group": parts["group"], args.label_col: labels_str,
                      "pert_type": obs["pert_type"].astype(str).values, "cell_iname": obs["cell_iname"].astype(str).values,
                      "pert_idose": obs["pert_idose"].astype(str).values, "pert_itime": obs["pert_itime"].astype(str).values}),
        pd.DataFrame({"sample_id": removed["sample_id"].values, "split": "excluded", "fold_of_group": removed["fold"].values,
                      "group": removed["group"].values}),
    ], ignore_index=True)
    split_df["label_in_train_vocab"] = split_df[args.label_col].isin(pert2label) if args.label_col in split_df else False
    split_df.to_csv(save_dir / f"split_fold{fold}.csv.gz", index=False, compression="gzip")

    split_summary = {
        "holdout": args.holdout, "fold": fold, "n_folds": n_folds,
        "n_train_profiles": int(len(train_idx)), "n_val_id_profiles": int(len(val_idx)),
        f"n_{test_name}_profiles": int(len(test_idx)), "n_excluded_profiles": int((split_df["split"] == "excluded").sum()),
        "n_train_perturbations": int(num_types), f"n_{test_name}_perturbations": int(len(set(labels_str[test_idx]))),
        f"n_{test_name}_profiles_in_train_vocab": int(test_in_vocab.sum()),
        "held_out_groups_first50": sorted(set(parts["group"][test_idx]))[:50],
        f"n_{test_name}_groups": int(len(set(parts["group"][test_idx]))),
        "n_cell_lines_train": int(len(set(obs["cell_iname"].astype(str).values[train_idx]))),
        f"n_cell_lines_{test_name}": int(len(set(obs["cell_iname"].astype(str).values[test_idx]))),
        f"{test_name}_pert_type_counts": {k: int(v) for k, v in
                                          pd.Series(obs["pert_type"].astype(str).values[test_idx]).value_counts().items()},
    }
    logger.info(json.dumps(split_summary, indent=2))

    # make the batch category column
    adata_lincs.obs["batch_id"] = adata_lincs.obs["project_code"].astype("category").cat.codes.values
    drug_labels_all = np.array([pert2label.get(p, -1) for p in labels_str], dtype=np.int64)
    adata_lincs.var["gene_name"] = adata_lincs.var.index.tolist()
    sig_id_all = np.arange(adata_lincs.n_obs, dtype=np.int64)       # row of the (filtered) data

    # --- model and vocab
    model_dir = Path(config.load_model)
    model_config_file = model_dir / "args.json"
    model_file = model_dir / "best_model.pt"
    vocab_file = model_dir / "vocab.json"
    vocab = GeneVocab.from_file(vocab_file)
    shutil.copy(vocab_file, save_dir / "vocab.json")
    shutil.copy(model_config_file, save_dir / "args.json")          # makes save_dir a model dir for embed_data
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)
    adata_lincs.var["id_in_vocab"] = [1 if gene in vocab else -1 for gene in adata_lincs.var["gene_name"]]
    gene_ids_in_vocab = np.array(adata_lincs.var["id_in_vocab"])
    logger.info(f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes in vocabulary of size {len(vocab)}.")
    adata_lincs = adata_lincs[:, adata_lincs.var["id_in_vocab"] >= 0].copy()
    with open(model_config_file, "r") as f:
        model_configs = json.load(f)
    logger.info(f"Resume model from {model_file}, the model args will override the config {model_config_file}.")
    embsize = model_configs["embsize"]
    nhead = model_configs["nheads"]
    d_hid = model_configs["d_hid"]
    nlayers = model_configs["nlayers"]

    # set up the preprocessor
    preprocessor = Preprocessor(
        use_key="X",  # the key in adata.layers to use as raw data
        filter_gene_by_counts=False,  # step 1
        filter_cell_by_counts=False,  # step 2
        normalize_total=False,  # 3. whether to normalize the raw data and to what sum
        result_normed_key="X_normed",  # the key in adata.layers to store the normalized data
        log1p=False,  # 4. whether to log1p the normalized data
        result_log1p_key="X_log1p",
        subset_hvg=False,  # 5. whether to subset the raw data to highly variable genes
        hvg_flavor="seurat_v3",
        binning=n_bins,  # 6. whether to bin the raw data and to what number of bins
        result_binned_key="X_binned",  # the key in adata.layers to store the binned data
    )
    preprocessor(adata_lincs, batch_key="batch_id")

    input_layer_key = {"normed_raw": "X_normed", "log1p": "X_normed", "binned": "X_binned"}[input_style]
    all_counts = (adata_lincs.layers[input_layer_key].A if issparse(adata_lincs.layers[input_layer_key])
                  else adata_lincs.layers[input_layer_key])
    genes = adata_lincs.var["gene_name"].tolist()
    batch_ids = np.array(adata_lincs.obs["batch_id"].tolist())
    num_batch_types = len(set(batch_ids))

    # the training profiles are put in a random order once; the DataLoader never shuffles
    train_feed_idx = train_idx[np.random.default_rng(config.seed).permutation(len(train_idx))]
    np.save(save_dir / f"train_order_fold{fold}.npy", obs.index.astype(str).values[train_feed_idx])
    train_data, valid_data = all_counts[train_feed_idx], all_counts[val_idx]
    train_drug_labels, valid_drug_labels = drug_labels_all[train_feed_idx], drug_labels_all[val_idx]
    train_batch_labels, valid_batch_labels = batch_ids[train_feed_idx], batch_ids[val_idx]
    train_sig_id, valid_sig_id = sig_id_all[train_feed_idx], sig_id_all[val_idx]
    assert (train_drug_labels >= 0).all() and (valid_drug_labels >= 0).all()

    vocab.set_default_index(vocab["<pad>"])
    gene_ids = np.array(vocab(genes), dtype=int)
    # tokenize and pad the data
    tokenized_train = tokenize_and_pad_batch(train_data, gene_ids, max_len=max_seq_len, vocab=vocab, pad_token=pad_token,
                                             pad_value=pad_value, append_cls=True, include_zero_gene=include_zero_gene)
    tokenized_valid = tokenize_and_pad_batch(valid_data, gene_ids, max_len=max_seq_len, vocab=vocab, pad_token=pad_token,
                                             pad_value=pad_value, append_cls=True, include_zero_gene=include_zero_gene)
    logger.info(f"train set number of samples: {tokenized_train['genes'].shape[0]}, \n\t feature length: {tokenized_train['genes'].shape[1]}")
    logger.info(f"valid set number of samples: {tokenized_valid['genes'].shape[0]}, \n\t feature length: {tokenized_valid['genes'].shape[1]}")
    test_counts = all_counts[test_idx[test_in_vocab]]                 # kept for the final classification pass
    test_drug_labels = drug_labels_all[test_idx[test_in_vocab]]
    test_batch_labels = batch_ids[test_idx[test_in_vocab]]
    test_sig_id = sig_id_all[test_idx[test_in_vocab]]
    del train_data, valid_data, all_counts, adata_lincs
    gc.collect()

    def prepare_data() -> Tuple[Dict[str, "torch.Tensor"], Dict[str, "torch.Tensor"]]:
        """Mask the values (mask_ratio 0: unchanged) and organise the data for the DataLoader."""
        masked_values_train = random_mask_value(tokenized_train["values"], mask_ratio=mask_ratio,
                                                mask_value=mask_value, pad_value=pad_value)
        masked_values_valid = random_mask_value(tokenized_valid["values"], mask_ratio=mask_ratio,
                                                mask_value=mask_value, pad_value=pad_value)
        train_data_pt = {"gene_ids": tokenized_train["genes"], "values": masked_values_train,
                         "target_values": tokenized_train["values"],
                         "batch_labels": torch.from_numpy(train_batch_labels).long(),
                         "drug_labels": torch.from_numpy(train_drug_labels).long(),
                         "sig_id": torch.from_numpy(np.array(train_sig_id)).long()}
        valid_data_pt = {"gene_ids": tokenized_valid["genes"], "values": masked_values_valid,
                         "target_values": tokenized_valid["values"],
                         "batch_labels": torch.from_numpy(valid_batch_labels).long(),
                         "drug_labels": torch.from_numpy(valid_drug_labels).long(),
                         "sig_id": torch.from_numpy(np.array(valid_sig_id)).long()}
        return train_data_pt, valid_data_pt

    class SeqDataset(Dataset):
        def __init__(self, data: Dict[str, "torch.Tensor"]):
            self.data = data

        def __len__(self):
            return self.data["gene_ids"].shape[0]

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self.data.items()}

    def prepare_dataloader(data_pt, batch_size: int, shuffle: bool = False, drop_last: bool = False,
                           num_workers: int = 0) -> DataLoader:
        if num_workers == 0:
            num_workers = min(len(os.sched_getaffinity(0)), batch_size // 2)
        return DataLoader(dataset=SeqDataset(data_pt), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                          num_workers=num_workers, pin_memory=True)

    # --- model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerModel(
        len(vocab), embsize, nhead, d_hid, nlayers, nlayers_cls=3, n_cls=num_types, vocab=vocab, dropout=dropout,
        pad_token=pad_token, pad_value=pad_value, do_mvc=False, do_dab=False, use_batch_labels=False,
        num_batch_labels=num_batch_types, domain_spec_batchnorm=False, input_emb_style=input_emb_style,
        n_input_bins=n_input_bins, cell_emb_style=cell_emb_style, mvc_decoder_style=mvc_decoder_style,
        ecs_threshold=0.0, explicit_zero_prob=False, use_fast_transformer=True, fast_transformer_backend="flash",
        pre_norm=False)
    try:  # load all model parameters
        model.load_state_dict(torch.load(model_file))
        logger.info(f"Loading all model params from {model_file}")
    except Exception:  # load only the parameters that match the model
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in torch.load(model_file).items()
                           if k in model_dict and v.shape == model_dict[k].shape}
        for k, v in pretrained_dict.items():
            logger.info(f"Loading params {k} with shape {v.shape}")
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    model.to(device)
    wandb.watch(model)

    criterion_cls = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-4 if config.amp else 1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, schedule_interval, gamma=config.schedule_ratio)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    def train(model: nn.Module, loader: DataLoader, epoch: int) -> None:
        """Train the model for one epoch."""
        model.train()
        total_loss, total_cls, total_error = 0.0, 0.0, 0.0
        start_time = time.time()
        num_batches = len(loader)
        for batch, batch_data in enumerate(loader):
            input_gene_ids = batch_data["gene_ids"].to(device)
            input_values = batch_data["values"].to(device)
            drug_labels = batch_data["drug_labels"].to(device)
            src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
            with torch.cuda.amp.autocast(enabled=amp):
                output_dict = model(input_gene_ids, input_values, src_key_padding_mask=src_key_padding_mask,
                                    batch_labels=None, CLS=True, CCE=False, MVC=False, ECS=False, do_sample=False)
                loss = 0.0
                metrics_to_log = {}
                loss_cls = criterion_cls(output_dict["cls_output"], drug_labels)
                loss = loss + loss_cls
                metrics_to_log.update({"train/cls": loss_cls.item()})
                error_rate = 1 - ((output_dict["cls_output"].argmax(1) == drug_labels).sum().item()) / drug_labels.size(0)
            model.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            with warnings.catch_warnings(record=True) as w:
                warnings.filterwarnings("always")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                               error_if_nonfinite=False if scaler.is_enabled() else True)
                if len(w) > 0:
                    logger.warning(f"Found infinite gradient. This may be caused by the gradient scaler. The current "
                                   f"scale is {scaler.get_scale()}. This warning can be ignored if no longer occurs "
                                   "after autoscaling of the scaler.")
            scaler.step(optimizer)
            scaler.update()
            wandb.log(metrics_to_log)
            total_loss += loss.item()
            total_cls += loss_cls.item()
            total_error += error_rate
            if batch % log_interval == 0 and batch > 0:
                cur_lr = scheduler.get_last_lr()[0]
                ms_per_batch = (time.time() - start_time) * 1000 / log_interval
                logger.info(f"| epoch {epoch:3d} | {batch:3d}/{num_batches:3d} batches | lr {cur_lr:05.4f} | "
                            f"ms/batch {ms_per_batch:5.2f} | loss {total_loss / log_interval:5.2f} | "
                            f"cls {total_cls / log_interval:5.2f} | err {total_error / log_interval:5.2f} | ")
                total_loss, total_cls, total_error = 0.0, 0.0, 0.0
                start_time = time.time()

    def evaluate(model: nn.Module, loader: DataLoader, epoch: int, return_raw: bool = False):
        """Validation loss and error rate, optionally the predictions."""
        model.eval()
        total_loss, total_error, total_num = 0.0, 0.0, 0
        predictions = []
        with torch.no_grad():
            for batch_data in loader:
                input_gene_ids = batch_data["gene_ids"].to(device)
                input_values = batch_data["values"].to(device)
                drug_labels = batch_data["drug_labels"].to(device)
                src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
                with torch.cuda.amp.autocast(enabled=amp):
                    output_dict = model(input_gene_ids, input_values, src_key_padding_mask=src_key_padding_mask,
                                        batch_labels=None, CLS=CLS, CCE=False, MVC=False, ECS=False, do_sample=False)
                    output_values = output_dict["cls_output"]
                    loss = criterion_cls(output_values, drug_labels)
                total_loss += loss.item() * len(input_gene_ids)
                accuracy = (output_values.argmax(1) == drug_labels).sum().item()
                total_error += (1 - accuracy / len(input_gene_ids)) * len(input_gene_ids)
                total_num += len(input_gene_ids)
                predictions.append(output_values.argmax(1).cpu().numpy())
        if return_raw:
            return np.concatenate(predictions, axis=0)
        wandb.log({"valid/mse": total_loss / total_num, "valid/err": total_error / total_num,
                   "valid/sum_mse_dab": total_loss / total_num, "epoch": epoch})
        return total_loss / total_num, total_error / total_num

    # --- fine-tuning loop: every epoch, keep the model with the lowest validation loss
    best_val_loss, best_state, best_model_epoch, curve, start_epoch = float("inf"), None, -1, [], 1
    last_file = save_dir / "last.pt"
    if args.resume and last_file.exists():
        state = torch.load(last_file, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_val_loss, best_model_epoch, curve = state["best_val_loss"], state["best_model_epoch"], state["curve"]
        best_state = torch.load(save_dir / "best_model.pt", map_location="cpu")
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        start_epoch = state["epoch"] + 1
        logger.info(f"resumed from {last_file}: epoch {state['epoch']} finished, best epoch {best_model_epoch}")
    wandb.define_metric("valid/mse", summary="min", step_metric="epoch")

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.time()
        train_data_pt, valid_data_pt = prepare_data()   # inside each epoch (the loop is designed for MLM)
        train_loader = prepare_dataloader(train_data_pt, batch_size=batch_size, shuffle=False, drop_last=False)
        valid_loader = prepare_dataloader(valid_data_pt, batch_size=eval_batch_size, shuffle=False, drop_last=False)
        if config.do_train:
            train(model, loader=train_loader, epoch=epoch)
        val_loss, val_err = evaluate(model, loader=valid_loader, epoch=epoch)
        elapsed = time.time() - epoch_start_time
        logger.info("-" * 89)
        logger.info(f"| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | valid loss/mse {val_loss:5.4f} | err {val_err:5.4f}")
        logger.info("-" * 89)
        curve.append({"epoch": epoch, "valid_loss": val_loss, "valid_error": val_err,
                      "lr": scheduler.get_last_lr()[0], "seconds": elapsed})
        pd.DataFrame(curve).to_csv(save_dir / "train_curve.csv", index=False)
        if val_loss < best_val_loss:
            best_val_loss, best_model_epoch = val_loss, epoch
            # finetune_scgpt_full_lincs.py kept copy.deepcopy(model) on the GPU; a CPU copy of the weights is the same model
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            torch.save(best_state, save_dir / "best_model.pt")
            logger.info(f"Best model with score {best_val_loss:5.4f}")
        scheduler.step()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_val_loss": best_val_loss,
                    "best_model_epoch": best_model_epoch, "curve": curve, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}, last_file)
        del train_loader, valid_loader, train_data_pt, valid_data_pt

    # --- classification of the held-out profiles whose perturbation is a training class (test() pass)
    model.load_state_dict(best_state)
    metrics: Dict[str, object] = {"best_epoch": best_model_epoch, "best_valid_loss": best_val_loss,
                                  "best_valid_error": float(pd.DataFrame(curve).set_index("epoch").loc[best_model_epoch, "valid_error"]),
                                  "epochs_run": len(curve)}
    if len(test_drug_labels):
        tokenized_test = tokenize_and_pad_batch(test_counts, gene_ids, max_len=max_seq_len, vocab=vocab,
                                                pad_token=pad_token, pad_value=pad_value, append_cls=True,
                                                include_zero_gene=include_zero_gene)
        test_data_pt = {"gene_ids": tokenized_test["genes"],
                        "values": random_mask_value(tokenized_test["values"], mask_ratio=mask_ratio,
                                                    mask_value=mask_value, pad_value=pad_value),
                        "target_values": tokenized_test["values"],
                        "batch_labels": torch.from_numpy(test_batch_labels).long(),
                        "drug_labels": torch.from_numpy(test_drug_labels).long(),
                        "sig_id": torch.from_numpy(test_sig_id).long()}
        test_loader = DataLoader(dataset=SeqDataset(test_data_pt), batch_size=eval_batch_size, shuffle=False,
                                 drop_last=False, num_workers=min(len(os.sched_getaffinity(0)), eval_batch_size // 2),
                                 pin_memory=True)
        predictions = evaluate(model, loader=test_loader, epoch=best_model_epoch, return_raw=True)
        metrics.update({
            f"{test_name}/n_profiles_classified": int(len(test_drug_labels)),
            f"{test_name}/accuracy": accuracy_score(test_drug_labels, predictions),
            f"{test_name}/precision_macro": precision_score(test_drug_labels, predictions, average="macro", zero_division=0),
            f"{test_name}/recall_macro": recall_score(test_drug_labels, predictions, average="macro", zero_division=0),
            f"{test_name}/macro_f1": f1_score(test_drug_labels, predictions, average="macro", zero_division=0)})
        label2pert = {v: k for k, v in pert2label.items()}
        pd.DataFrame({"sample_id": obs.index.astype(str).values[test_sig_id],
                      "true_pert_id": [label2pert[i] for i in test_drug_labels],
                      "pred_pert_id": [label2pert[i] for i in predictions]}).to_csv(
            save_dir / f"{test_name}_predictions_fold{fold}.csv.gz", index=False, compression="gzip")
        logger.info(f"[{test_name}] " + " | ".join(f"{k}: {v}" for k, v in metrics.items() if k.startswith(test_name)))
        del tokenized_test, test_data_pt, test_loader

    payload = {"fold": fold, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "recipe": "finetune_scgpt_full_lincs.py; fixed training order; no early stopping",
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "split_summary": split_summary, "metrics": metrics}
    (save_dir / f"metrics_fold{fold}.json").write_text(json.dumps(payload, indent=2, default=str))
    done_file_of(args).write_text(json.dumps(payload, indent=2, default=str))
    if last_file.exists():
        last_file.unlink()               # training finished: the resume checkpoint is no longer needed
    wandb.log({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    wandb.finish()
    logger.info(f"fold {fold} trained -> {save_dir}")
    del model, optimizer, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def export_embeddings(args) -> None:
    """
    Embeddings of the training, validation and held-out profiles (scg.tasks.embed_data on
    the level-3 expression, batch size 64), read and embedded in chunks of --emb-chunk-size rows in file order.
    """
    fold = args.fold
    save_dir = Path(args.output_dir) / f"fold_{fold}"
    test_name = test_split_name(args.holdout)
    names = ["train", "val_id", test_name]
    targets = {name: save_dir / f"embeddings_{name}_fold{fold}.h5ad" for name in names}
    if all(t.exists() for t in targets.values()):
        print(f"embeddings of fold {fold} already written")
        return
    split = pd.read_csv(save_dir / f"split_fold{fold}.csv.gz", usecols=["sample_id", "split"], dtype=str)
    status = split.set_index("sample_id")["split"]
    set_seed(args.seed)                 # embed_data breaks binning ties at random
    adata = sc.read_h5ad(args.adata_path, backed="r")
    var = adata.var.copy()
    var.set_index(var[args.gene_col], inplace=True)       # as in 02_Obtain_Embeddings/obtain_embeddings.py
    row_split = status.reindex(adata.obs_names.astype(str)).fillna("excluded").to_numpy()
    pieces = {name: [] for name in names}
    rows_of = {name: [] for name in names}
    for start in range(0, adata.n_obs, args.emb_chunk_size):
        stop = min(start + args.emb_chunk_size, adata.n_obs)
        keep = np.flatnonzero(np.isin(row_split[start:stop], names))
        if not len(keep):
            continue
        began = time.monotonic()
        block = adata.X[start:stop]
        block = np.asarray(block.toarray() if issparse(block) else block, dtype=np.float32)[keep]
        chunk = AnnData(X=block, obs=adata.obs.iloc[start + keep].copy(), var=var.copy())
        embedding = np.asarray(scg.tasks.embed_data(chunk, save_dir, gene_col=args.gene_col,
                                                    batch_size=args.emb_batch_size, return_new_adata=True).X,
                               dtype=np.float32)
        for name in names:
            sel = row_split[start + keep] == name
            pieces[name].append(embedding[sel])
            rows_of[name].append(start + keep[sel])
        print(f"rows {start:,}-{stop:,}: {len(keep):,} profiles embedded in {(time.monotonic() - began) / 60:.1f} min",
              flush=True)
    for name in names:
        rows = np.concatenate(rows_of[name])
        emb = np.concatenate(pieces[name])
        if len(rows) != int((row_split == name).sum()) or not np.isfinite(emb).all():
            raise ValueError(f"{name}: {len(rows)} embedded profiles, expected {(row_split == name).sum()}")
        obs = adata.obs.iloc[rows].copy()
        obs["cv_fold"] = fold
        obs["cv_split"] = name
        out = AnnData(obs=obs, obsm={"X_scGPT": emb})
        out.uns["config_json"] = json.dumps({"model_dir": str(save_dir), "adata_path": str(args.adata_path),
                                             "pipeline": "scg.tasks.embed_data (L2-normalised <cls> embedding)",
                                             "batch_size": args.emb_batch_size})
        tmp = targets[name].with_name(targets[name].stem + ".tmp.h5ad")
        out.write_h5ad(tmp)
        os.replace(tmp, targets[name])
        print(f"wrote {targets[name]} {emb.shape}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.make_splits_only:
        make_fold_table(args, read_obs(args.adata_path))
        return
    if not SCGPT_AVAILABLE:
        raise ImportError(f"Training dependencies could not be imported: {SCGPT_IMPORT_ERROR}")
    if done_file_of(args).exists():
        print(f"{done_file_of(args)} exists: training of this fold has finished, only the embeddings are written")
    elif args.embed_only:
        raise FileNotFoundError(f"--embed-only but training has not finished ({done_file_of(args)} is missing).")
    else:
        train_fold(args)
    if not args.no_save_embeddings:
        export_embeddings(args)


if __name__ == "__main__":
    main()
