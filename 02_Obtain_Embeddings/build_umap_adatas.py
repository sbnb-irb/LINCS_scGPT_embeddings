# Derived AnnData files for the figures: compound-only subsets, GEx principal components and the
# UMAP coordinates of Figure 2A and Figure 3D.
#
# Input: an embedding file written by obtain_embeddings.py (X = level-3 expression on the 968 genes
# of the scGPT vocabulary, obsm['X_scGPT'] = the model embedding). The output keeps X, obs and var
# and adds obsm['X_umap'] (and obsm['X_pca'] with --n-pcs), computed on --use-rep: 'X_scGPT' for the
# model space, 'X_pca' for the GEx space. The four commands that build the files the figures read
# are in the README.
#
# Memory: the UMAP of the compound subset (1,805,178 of the 3,025,700 profiles) needs about 200 GB.

import argparse
from pathlib import Path

import scanpy as sc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compound subsets, GEx PCA and UMAP coordinates.")
    parser.add_argument("--input", required=True, help="Embedding .h5ad from obtain_embeddings.py.")
    parser.add_argument("--output", required=True, help="Output .h5ad.")
    parser.add_argument("--compounds-only", action="store_true",
                        help="Keep only the compound profiles (obs['pert_type'] == 'trt_cp').")
    parser.add_argument("--use-rep", default="X_scGPT", choices=["X_scGPT", "X_pca"],
                        help="Representation the neighbour graph and the UMAP are computed on.")
    parser.add_argument("--n-pcs", type=int, default=50, help="Principal components, with --use-rep X_pca.")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--random-state", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input)
    if args.compounds_only:
        adata = adata[adata.obs["pert_type"] == "trt_cp"].copy()

    # coordinates of the input file refer to the whole dataset: recompute them here
    for key in ("X_umap", "X_pca"):
        adata.obsm.pop(key, None)
    for key in ("umap", "neighbors", "pca"):
        adata.uns.pop(key, None)

    if args.use_rep == "X_pca":
        sc.pp.pca(adata, n_comps=args.n_pcs, zero_center=True, random_state=args.random_state)

    sc.pp.neighbors(adata, use_rep=args.use_rep, n_neighbors=args.n_neighbors,
                    random_state=args.random_state)
    sc.tl.umap(adata, random_state=args.random_state)

    # the graph itself is not read downstream and would double the file size
    for key in ("distances", "connectivities"):
        adata.obsp.pop(key, None)

    adata.write_h5ad(output_path)
    print(f"{output_path}: {adata.n_obs} profiles x {adata.n_vars} genes, obsm {sorted(adata.obsm)}")


if __name__ == "__main__":
    main()
