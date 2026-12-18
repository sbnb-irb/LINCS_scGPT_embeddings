#!/usr/bin/env python
"""
analyze_cv_full.py restricted to the HQ profiles: the same tables (same parts, definitions and arguments), computed
only on the profiles of the HQ set (LINCS_2020_adata_hq.h5ad, 465,696 profiles), for queries and references alike.

The models are unchanged (the full-LINCS CV folds and, for --holdout nocv, the full-LINCS model); only the
evaluation set is reduced to HQ profiles.
Every non-HQ profile is removed from the training and held-out sets right after loading (nocv: from all profiles,
before the validation-vs-training split), and everything else runs as in analyze_cv_full.py: profiles per
perturbation, eligible queries, sampled compounds and the projection are all taken among HQ profiles.
GEx comes from the full-LINCS level-3 file, identical to the HQ file's for these profiles.

Outputs: 07_Holdouts/Results_HQprofiles/<same layout as Results/> (--out-root overrides).

    python analyze_cv_full_hqprofiles.py --holdout pert_id --fold 0
    python analyze_cv_full_hqprofiles.py --holdout nocv
"""

import argparse
import sys
from pathlib import Path

import h5py
import pandas as pd

import analyze_cv_full as A

HQ_H5AD = A.LEVEL3 / "LINCS_2020_adata_hq.h5ad"
OUT_ROOT = A.OOD_DIR / "Results_HQprofiles"

_HQ_IDS = None


def hq_ids(path):
    global _HQ_IDS
    if _HQ_IDS is None:
        with h5py.File(path, "r") as f:
            obs = f["obs"]
            _HQ_IDS = pd.Index(A._obs_column(obs, obs.attrs["_index"]).astype(str))
        A.log(f"HQ set: {len(_HQ_IDS):,} profiles ({path})")
    return _HQ_IDS


def restrict(reps, obs, label):
    keep = obs.sample_id.isin(_HQ_IDS).to_numpy()
    A.log(f"{label}: {keep.sum():,} of {len(obs):,} profiles are HQ, "
          f"{obs.pert_id[keep].nunique():,} perturbations")
    return {name: mat[keep] for name, mat in reps.items()}, obs.loc[keep].reset_index(drop=True)


_load_fold, _load_full_model = A.load_fold, A.load_full_model


def load_fold_hq(args, gex):
    (reps_tr, obs_tr), (reps_te, obs_te), test_split, info = _load_fold(args, gex)
    reps_tr, obs_tr = restrict(reps_tr, obs_tr, "train")
    reps_te, obs_te = restrict(reps_te, obs_te, test_split)
    info = {"evaluation_set": "HQ profiles", "all_profiles": info,
            "train": {"n_profiles": len(obs_tr), "n_perturbations": int(obs_tr.pert_id.nunique())},
            test_split: {"n_profiles": len(obs_te), "n_perturbations": int(obs_te.pert_id.nunique())}}
    return (reps_tr, obs_tr), (reps_te, obs_te), test_split, info


def load_full_model_hq(args, gex):
    reps, obs, info = _load_full_model(args, gex)
    reps, obs = restrict(reps, obs, "all profiles")
    info = {"evaluation_set": "HQ profiles", "all_profiles": info, "n_profiles": len(obs),
            "n_perturbations": int(obs.pert_id.nunique()), "n_train": int((obs.split == "train").sum()),
            "n_val": int((obs.split == "val").sum())}
    return reps, obs, info


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--hq-path", default=str(HQ_H5AD), help="h5ad whose profiles form the evaluation set")
    own, rest = p.parse_known_args(argv)
    if "--out-root" not in rest:
        rest += ["--out-root", str(OUT_ROOT)]
    hq_ids(own.hq_path)
    A.load_fold, A.load_full_model = load_fold_hq, load_full_model_hq
    A.main(rest)


if __name__ == "__main__":
    main()
