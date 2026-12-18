# Reference and query files of the two nearest-neighbor searches of section 5 of the README.
#
# Input: an embedding file written by obtain_embeddings.py. The subsets keep X, obs, var and
# obsm['X_scGPT'] unchanged and drop the UMAP and the neighbour graph of the whole dataset, which do
# not apply to a subset and are not read by NN_calculation.py.
#
# Written, with <space> the part of the input name after 'LINCS_2020_adata_':
#   LINCS_2020_adata_sh_<space>.h5ad                 shRNA profiles, pert_type 'trt_sh'
#   LINCS_2020_adata_cmp_annotated_<space>.h5ad      compound profiles of the compounds with a mechanism
#   LINCS_2020_adata_cmp_unannotated_<space>.h5ad    compound profiles of the compounds without one
#
# A compound has a mechanism when its pert_id carries a non-empty 'moa' in compoundinfo_beta.txt, the
# same rule as pert_id2moa.pkl (00_Build_intermediate_files.py) and as MoA_inference.ipynb.
#
# RUN EXAMPLE
# python 02_Obtain_Embeddings/build_search_subsets.py \
#   --input ./Data/LINCS_2020_adata_scGPT_FT.h5ad \
#   --compoundinfo ./Data/Metadata/compoundinfo_beta.txt \
#   --output-dir ./Data

import argparse
from pathlib import Path

import pandas as pd
import scanpy as sc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reference and query subsets of the neighbour searches.")
    parser.add_argument("--input", required=True, help="Embedding .h5ad from obtain_embeddings.py.")
    parser.add_argument("--compoundinfo", default="./Data/Metadata/compoundinfo_beta.txt",
                        help="LINCS compound metadata, the source of the mechanism annotation.")
    parser.add_argument("--output-dir", default="./Data", help="Where the subsets are written.")
    return parser.parse_args()


def subset_name(stem: str, tag: str) -> str:
    """LINCS_2020_adata_scGPT_FT + 'sh' -> LINCS_2020_adata_sh_scGPT_FT."""
    marker = "_adata_"
    if marker in stem:
        return stem.replace(marker, f"{marker}{tag}_", 1)
    return f"{stem}_{tag}"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem

    info = pd.read_csv(args.compoundinfo, sep="\t", dtype=str).fillna("")
    annotated = set(info.loc[info["moa"] != "", "pert_id"])
    print(f"{len(annotated):,} compounds with a mechanism in {Path(args.compoundinfo).name}")

    adata = sc.read_h5ad(args.input)
    # the coordinates and the graph of the input file refer to the whole dataset
    for key in ("X_umap", "X_pca"):
        adata.obsm.pop(key, None)
    for key in ("umap", "neighbors", "pca"):
        adata.uns.pop(key, None)
    for key in ("distances", "connectivities"):
        adata.obsp.pop(key, None)

    is_compound = adata.obs["pert_type"] == "trt_cp"
    has_moa = adata.obs["pert_id"].isin(annotated)
    subsets = [("sh", adata.obs["pert_type"] == "trt_sh"),
               ("cmp_annotated", is_compound & has_moa),
               ("cmp_unannotated", is_compound & ~has_moa)]

    for tag, mask in subsets:
        output_path = output_dir / f"{subset_name(stem, tag)}.h5ad"
        subset = adata[mask.values].copy()
        subset.write_h5ad(output_path)
        print(f"{output_path.name}: {subset.n_obs:,} profiles, "
              f"{subset.obs['pert_id'].nunique():,} perturbagens")


if __name__ == "__main__":
    main()
