#!/usr/bin/env python
"""
Macro-F1, balanced accuracy and top-k accuracy for the full-LINCS cross-validation.

Protocol, on the full-LINCS folds of this folder:
a LargeMLP probe (the manuscript's classifier) is trained on each frozen representation of a fold's
training profiles and scored on that fold's held-out profiles. Representations are `scGPT_FT`
(the fold's fine-tuned embedding) and `GEx` (the 978 landmark genes of the source level-3 file).

One job per hold-out:

    python classify_cv_full.py --holdout profile
    python classify_cv_full.py --holdout pert_id
    python classify_cv_full.py --holdout scaffold
    python classify_cv_full.py --holdout cell_line
    python classify_cv_full.py --holdout dose

Writes `Results/Classification/classifiers_<holdout>_per_fold.csv`, read by
`05_Classification_metrics.ipynb`. An existing table is kept unless --overwrite is given.

Evaluation sets:
  - `val_id`   : in-distribution validation profiles of the fold (also used for early stopping).
  - `test_ood_known` (cell_line, dose): held-out profiles RESTRICTED to perturbations that also
                 occur in that fold's training set -- "can a known perturbation be recognised in a
                 context the probe never trained on". Profiles of unseen perturbations are dropped,
                 not counted as errors.
  - `test_id`  (profile): the profile hold-out's own `test` split, where every class is known.
  - pert_id and scaffold have NO scorable third split: their held-out labels are outside the
    training vocabulary by construction (asserted below), so closed-set classification is not
    well-posed there and only `val_id` is reported.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path("..")
OOD = ROOT / "07_Holdouts"
LOGS = OOD / "Training_logs"
LEVEL3 = Path("../Data")

CV_DIRS = {
    "profile": LOGS / "Profile/CV_profile_holdout_full",
    "pert_id": LOGS / "Pert_id/CV_pert_holdout_full",
    "scaffold": LOGS / "Scaffold/CV_scaffold_holdout_full",
    "cell_line": LOGS / "Cell_line/CV_cellline_holdout_full",
    "dose": LOGS / "Dose/CV_dose_holdout_full",
}
CV_FOLDS = {
    "profile": [0],
    "pert_id": [0, 1, 2, 3, 4],
    "scaffold": [0, 1, 2, 3, 4],
    "cell_line": [0, 2, 3, 7, 9],
    "dose": [0, 1],
}
# held-out labels are outside the classifier vocabulary by construction -> val_id only
OPEN_SET_TEST_OOD = {"pert_id", "scaffold"}
# the profile hold-out's third split is in-distribution and saved without the "_ood" suffix
IN_DISTRIBUTION_TEST_SPLITS = {"profile": "test"}
# scaffold and dose only ever hold out compounds: genetic/ligand/control profiles stay in
# training in every fold, so they would otherwise dilute val_id with perturbation types the
# split was never designed to test
COMPOUND_ONLY_SPLITS = {"scaffold", "dose"}
COMPOUND_PERT_TYPE = "trt_cp"

REPRESENTATIONS = ["scGPT_FT", "GEx"]
SHOW_K = [1, 5, 10, 25, 50, 100]
SEED = 0
PROBE_PARAMS = dict(num_hidden_layers=3, batch_size=1024, lr=1e-3, max_epochs=50, patience=3)

_T0 = time.time()


def log(msg):
    el = time.time() - _T0
    print(f"[{int(el // 3600):02d}h{int(el % 3600 // 60):02d}m{int(el % 60):02d}s] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def _obs_column(obs, name):
    node = obs[name]
    if isinstance(node, h5py.Group):  # categorical
        cats = node["categories"][:]
        codes = node["codes"][:]
        return np.asarray(cats)[codes]
    return node[:]


class LincsGEx:
    """Level-3 expression of LINCS_2020_adata.h5ad (dense float32), looked up by sample_id.

    Same loader as analyze_cv_full.py: the whole matrix (3,025,700 x 978) is held in memory
    once per job, which is why this runs on the cluster rather than in the notebook.
    """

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


def load_fold(cv_dir, fold, split, gex, compound_only):
    """({representation: matrix}, obs) for one split of one fold, in file order."""
    path = cv_dir / f"fold_{fold}" / f"embeddings_{split}_fold{fold}.h5ad"
    with h5py.File(path, "r") as f:
        emb = np.ascontiguousarray(f["obsm"]["X_scGPT"][:], dtype=np.float32)
        obs_g = f["obs"]
        obs = pd.DataFrame({
            "sample_id": _obs_column(obs_g, obs_g.attrs["_index"]).astype(str),
            "pert_id": _obs_column(obs_g, "pert_id").astype(str),
            "pert_type": _obs_column(obs_g, "pert_type").astype(str),
        })

    if compound_only:
        keep = (obs["pert_type"] == COMPOUND_PERT_TYPE).to_numpy()
        emb = emb[keep]
        obs = obs.loc[keep].reset_index(drop=True)

    return {"scGPT_FT": emb, "GEx": gex.take(obs["sample_id"].values)}, obs


def load_label_map(cv_dir, fold):
    """pert_id -> integer label, written at split-construction time (not a model output)."""
    return json.load(open(cv_dir / f"fold_{fold}" / "label_map.json"))["pert2label"]


def compact_label_map(pert_ids):
    """0..n-1 labels over exactly the perturbations present.

    Used for the compound-only splits: their label_map.json was built from ALL training
    perturbations, so after trt_cp filtering most classes would never appear in y_train and
    the output layer (and the random-expectation baseline) would be several times too large.
    """
    return {p: i for i, p in enumerate(pd.unique(pert_ids))}


# ----------------------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred, true_rank=None, n_classes=None, ks=SHOW_K):
    """Accuracy, balanced accuracy, macro/weighted F1, macro precision/recall, top-k accuracy.

    The macro averages are restricted to the classes actually present in y_true: passing the
    probe's full class space instead would score a class with zero queries in this evaluation
    set as a hard miss, although the probe was never asked to predict it. That restriction
    matches what balanced_accuracy_score does internally.

    `true_rank[i]` is the 0-based rank of the correct class in profile i's score vector, so
    top-k accuracy is mean(true_rank < k). It is accumulated batch by batch in `eval_probe`
    rather than from a full (n_eval x n_classes) probability matrix, which would be 168 GB for
    the profile hold-out's test split alone. The two are identical: sklearn's
    top_k_accuracy_score also counts a profile as a hit exactly when fewer than k classes
    outscore its true class (ties resolved the same way, see `eval_probe`).
    """
    n_classes = int(n_classes) if n_classes is not None else len(np.unique(y_true))
    queried = np.unique(y_true)
    out = {
        "n_queries": len(y_true),
        "n_classes": n_classes,
        "n_classes_queried": len(queried),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=queried, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=queried, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=queried, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", labels=queried, zero_division=0),
        "random_expectation_accuracy": (1.0 / n_classes) if n_classes else np.nan,
    }
    if true_rank is not None:
        for k in ks:
            if k < n_classes:
                out[f"top{k}_accuracy"] = float((true_rank < k).mean())
    return out


# ----------------------------------------------------------------------------- probe
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LargeMLP(nn.Module):
    """The classifier: `num_hidden_layers` blocks of Linear -> ReLU -> LayerNorm at the input width,
    then a linear output layer."""

    def __init__(self, input_dim, hidden_dim, num_hidden_layers, output_dim):
        super().__init__()
        layers = []
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_dim if layers else input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.Linear(hidden_dim if layers else input_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fit_probe(X_train, y_train, X_stop, y_stop, n_classes, params=PROBE_PARAMS, seed=SEED):
    """Train one LargeMLP exactly as the manuscript did: Adam(1e-3), CrossEntropyLoss,
    batch 1024, early stopping on validation loss (patience 3, best epoch restored)."""
    torch.manual_seed(seed)
    input_dim = X_train.shape[1]
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long()),
        batch_size=params["batch_size"], shuffle=True,
    )
    stop_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_stop), torch.from_numpy(y_stop).long()),
        batch_size=params["batch_size"], shuffle=False,
    )
    model = LargeMLP(input_dim, input_dim, params["num_hidden_layers"], n_classes).to(_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    criterion = nn.CrossEntropyLoss()

    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(params["max_epochs"]):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in stop_loader:
                total += criterion(model(xb.to(_DEVICE)), yb.to(_DEVICE)).item()
        avg = total / len(stop_loader)
        log(f"    epoch {epoch + 1:2d}: val loss {avg:.4f}" + ("  *" if avg < best_loss else ""))

        if avg < best_loss:
            best_loss, stale = avg, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= params["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def eval_probe(clf, X_eval, y_eval, n_classes, batch_size=1024):
    """Predicted label and the true class's rank per profile, accumulated batch by batch.

    Only two length-n_eval vectors are kept, never the (n_eval x n_classes) score matrix: for
    the profile hold-out that matrix would be 594,553 x 75,666 float32 = 168 GB and is what
    killed the first run of this script. The rank is the number of classes scoring strictly
    higher than the true one, so ties count in the profile's favour, as in
    sklearn's top_k_accuracy_score. Softmax is monotone, so ranking the logits is equivalent.
    """
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_eval), torch.from_numpy(y_eval).long()),
        batch_size=batch_size, shuffle=False,
    )
    preds, ranks = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = clf(xb.to(_DEVICE))
            preds.append(logits.argmax(dim=1).cpu())
            true_score = logits.gather(1, yb.to(_DEVICE).unsqueeze(1))
            ranks.append((logits > true_score).sum(dim=1).cpu())
    # the output columns are 0..n_classes-1 in that fixed order (no sklearn `classes_`)
    return classification_metrics(y_eval, torch.cat(preds).numpy(),
                                  true_rank=torch.cat(ranks).numpy(), n_classes=n_classes)


# ----------------------------------------------------------------------------- driver
def run(holdout, args):
    cv_dir = CV_DIRS[holdout]
    compound_only = holdout in COMPOUND_ONLY_SPLITS
    eval_test_ood = holdout not in OPEN_SET_TEST_OOD and holdout not in IN_DISTRIBUTION_TEST_SPLITS
    in_dist_split = IN_DISTRIBUTION_TEST_SPLITS.get(holdout)

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"classifiers_{holdout}_per_fold.csv"
    if out_csv.exists() and not args.overwrite:
        log(f"{out_csv} exists; nothing to do (--overwrite to recompute)")
        return

    gex = LincsGEx(args.adata_path)
    rows = []
    for fold in CV_FOLDS[holdout]:
        if not (cv_dir / f"fold_{fold}").exists():
            log(f"fold {fold}: not trained yet, skipped")
            continue

        log(f"=== {holdout} fold {fold}: loading train / val_id"
            + (" (trt_cp only)" if compound_only else ""))
        train_reps, train_obs = load_fold(cv_dir, fold, "train", gex, compound_only)
        val_reps, val_obs = load_fold(cv_dir, fold, "val_id", gex, compound_only)

        pert2label = compact_label_map(train_obs["pert_id"]) if compound_only else load_label_map(cv_dir, fold)
        n_classes = len(pert2label)
        y_train = train_obs["pert_id"].map(pert2label).values
        y_val = val_obs["pert_id"].map(pert2label).values
        assert not pd.isna(y_train).any() and not pd.isna(y_val).any(), \
            "a training/validation perturbation is missing from the fold's label map"
        y_train, y_val = y_train.astype(np.int64), y_val.astype(np.int64)
        log(f"    {len(y_train):,} train, {len(y_val):,} val_id, {n_classes:,} classes")

        test_reps = test_obs = y_test = test_mask = None
        n_dropped = n_kept = 0
        if eval_test_ood:
            test_reps, test_obs = load_fold(cv_dir, fold, "test_ood", gex, compound_only)
            test_mask = test_obs["pert_id"].isin(pert2label.keys()).to_numpy()
            n_kept, n_dropped = int(test_mask.sum()), int((~test_mask).sum())
            y_test = test_obs.loc[test_mask, "pert_id"].map(pert2label).values.astype(np.int64)
            log(f"    test_ood restricted to known perturbations: {n_kept:,} kept, "
                f"{n_dropped:,} dropped (never seen in training)")
        elif in_dist_split:
            test_reps, test_obs = load_fold(cv_dir, fold, in_dist_split, gex, compound_only)
            y_id = test_obs["pert_id"].map(pert2label).values
            assert not pd.isna(y_id).any(), "an in-distribution test class is missing from the label map"
            y_test = y_id.astype(np.int64)
            n_kept = len(y_test)
            log(f"    scoring in-distribution '{in_dist_split}' split: {n_kept:,} profiles")
        else:
            # pert_id / scaffold: assert the vocabulary claim this script relies on
            t_reps, t_obs = load_fold(cv_dir, fold, "test_ood", gex, compound_only)
            overlap = int(t_obs["pert_id"].isin(pert2label.keys()).sum())
            assert overlap == 0, f"{overlap} held-out profiles DO carry a training label"
            log(f"    test_ood: 0 / {len(t_obs):,} profiles carry a training label -> val_id only")
            del t_reps, t_obs

        for rep in REPRESENTATIONS:
            log(f"  {holdout} fold {fold} | {rep}: probe on {train_reps[rep].shape}, {n_classes:,} classes")
            clf = fit_probe(train_reps[rep], y_train, val_reps[rep], y_val, n_classes)

            m = eval_probe(clf, val_reps[rep], y_val, n_classes)
            m.update({"fold": fold, "representation": rep, "eval_set": "val_id"})
            rows.append(m)
            log(f"    val_id: acc {m['accuracy']:.4f}  bal {m['balanced_accuracy']:.4f}  "
                f"macroF1 {m['macro_f1']:.4f}  top10 {m.get('top10_accuracy', float('nan')):.4f}")

            if n_kept > 0 and test_reps is not None:
                X = test_reps[rep][test_mask] if test_mask is not None else test_reps[rep]
                m = eval_probe(clf, X, y_test, n_classes)
                m.update({"fold": fold, "representation": rep,
                          "eval_set": "test_ood_known" if eval_test_ood else "test_id",
                          "n_test_dropped_unseen_class": n_dropped})
                rows.append(m)
                log(f"    {m['eval_set']}: acc {m['accuracy']:.4f}  bal {m['balanced_accuracy']:.4f}  "
                    f"macroF1 {m['macro_f1']:.4f}  top10 {m.get('top10_accuracy', float('nan')):.4f}")

            del clf
            if _DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        del train_reps, val_reps, train_obs, val_obs, test_reps, test_obs
        gc.collect()

    if not rows:
        log("no fold produced results")
        return
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    log(f"wrote {out_csv} ({len(rows)} rows)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", required=True, choices=sorted(CV_DIRS))
    p.add_argument("--out-root", default=str(OOD / "Results/Classification"))
    p.add_argument("--adata-path", default=str(LEVEL3 / "LINCS_2020_adata.h5ad"), help="level-3 GEx")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    log(f"device {_DEVICE} | hold-out {args.holdout} | representations {REPRESENTATIONS}")
    run(args.holdout, args)
    log("done")


if __name__ == "__main__":
    main()
