# Task-adapted biological foundation models uncover perturbation-centric representations

Pipeline and analysis code for fine-tuning `scGPT` on LINCS L1000 gene expression profiles to learn
perturbation-centered representations. The resulting embedding spaces support downstream analyses including
perturbation recovery, mechanism-of-action inference, compound-target prioritization, and contextualization of
external perturbational datasets.

It contains the training and analysis workflow, with the scripts and notebooks that produce every figure.

## Overview

The workflow is organized as numbered stages:

1. Build an AnnData object from LINCS Level 3 data.
2. Fine-tune `scGPT` on LINCS profiles.
3. Extract embeddings into `.h5ad` files.
4. Compute nearest-neighbor distances between embeddings.
5. Extract biological knowledge from the embedding space.
6. Main downstream analysis together with figure panels.
7. Baseline representations compared with the fine-tuned embedding.
8. Structured hold-outs of perturbations, scaffolds, cell lines and doses.
9. Contextualization of external datasets.

## Repository Layout

```text
LINCS_scGPT_embeddings/
├── 00_Build_adata_from_LINCS.ipynb       Build AnnData object from LINCS data
├── 00_Build_intermediate_files.py        Mechanism annotation of Data/Intermediate_files/
├── 01_Fine_Tuning/                       scGPT fine-tuning script
│   ├── finetune_scgpt_full_lincs.py
│   └── Models/                           Fine-tuned model checkpoints (full_ft, HQ_ft)
├── 02_Obtain_Embeddings/                 Embedding extraction scripts
│   ├── obtain_embeddings.py
│   ├── build_umap_adatas.py              Compound subsets, GEx principal components and UMAP coordinates
│   └── build_search_subsets.py           Reference and query subsets of the neighbour searches
├── 03_Distance_Integration/              Nearest-neighbor distance calculation between embeddings
│   └── NN_calculation.py
├── 04_Knowledge_Extraction/              MoA inference and compound-genetic perturbation analyses
│   ├── MoA_inference.ipynb
│   ├── Compound_genetic_similarity.ipynb
│   └── geneSetLibrary_*.txt
├── 05_Figures/                           Analysis notebooks and code to reproduce figure panels
│   ├── Figure2.ipynb                     Perturbation space validation
│   ├── Figure3.ipynb                     Recovery of orthogonal relationships by scGPT embeddings
│   ├── Figure4.ipynb                     Uncover novel relationships in the embedding space
│   ├── Figure5.ipynb                     Contextualization of new dataset
│   ├── Supplementary/                    One notebook per supplementary figure
│   └── Supplementary_Table1.ipynb        Clustering metrics, with the baselines
├── 06_Baselines/                         Representations compared with the fine-tuned embedding
│   ├── 01_MLP_baselines_full_LINCS.ipynb      supervised MLP on binned and log2 inputs
│   ├── 02_scGPT_MLM_baseline.py               scGPT + masked-value loss, random or pretrained init
│   ├── 03_TranSiGen_shared_consensus.ipynb    TranSiGen on the shared consensus set
│   ├── 04_TranSiGen_panels.ipynb
│   └── 05_all_baselines_figures.ipynb         all representations, side by side
├── 07_Holdouts/                          Structured hold-outs on the full LINCS dataset
│   ├── Annotation_finetuning_2026_CV_full_paperFT.py   splits and per-fold fine-tuning
│   ├── analyze_cv_full.py, analyze_cv_full_hqprofiles.py, classify_cv_full.py
│   ├── 02_Summary_across_holdouts_full*.ipynb
│   ├── 03_Scaffold_holdout_chemical_similarity.ipynb
│   └── 05_Classification_metrics.ipynb
├── 08_External_validation/               External perturbational datasets
│   ├── sct384/                           384-well transcriptomics
│   └── GSE51212/
├── 09_Rebuttal/                          Analyses that appear only in the response to reviewers
├── Data/
│   └── Intermediate_files/
├── Results/
└── README.md
```

Notebooks read and write paths relative to their own folder, so each one runs from the directory it sits in.

## Data availability

The embedding files are not included in this GitHub repository because of their large file size. They are provided
through Zenodo, and the notebooks read them from `Data/` under the names used in the code.

Zenodo record: https://zenodo.org/records/20925618

The fine-tuned checkpoints `full_ft` and `HQ_ft` are included in
[01_Fine_Tuning/Models/](./01_Fine_Tuning/Models/). The pre-trained `scGPT_human` checkpoint that the fine-tuning
starts from is not: download it from the scGPT release into `01_Fine_Tuning/Models/scGPT_human/`.

The profile-level split of the fine-tuning is in
[01_Fine_Tuning/Results/full/](./01_Fine_Tuning/Results/full/), so that the MLP baselines train on the same profiles.
The nearest-neighbor distance matrices and the fine-tuning tensors are too large to store, and are available upon
request.

Four small files of the Zenodo record pin 2D representations:
`Results/Figure2/panelC_sample.csv`, `Results/Figure2/panelA_umap.npz`, `Results/Figure3/panelD_umap.npz` and
`Results/Figure4/panelB_tsne.csv`. Without them the notebooks draw again.

This repository does not include LINCS Level 3 matrices and metadata, FRoGS compound-target annotations, Chemical
Checker signatures or the external datasets. Please download them from their original sources:

- https://clue.io/data/CMap2020#LINCS2020
- https://github.com/chenhcs/FRoGS/blob/main/data/cpd_gene_pairs.csv
- https://chemicalchecker.org (release `2024_02`, the release every analysis uses)
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1240552

LINCS metadata (`compoundinfo_beta.txt`, `instinfo_beta.txt`, `siginfo_beta.txt`) goes in `Data/Metadata/` and the Chemical Checker release in `Data/ChemicalChecker/`, read as
`Data/ChemicalChecker/full/B/B4/B4.001/sign3/sign3.h5`. `Data/Intermediate_files/` holds the annotation the analyses
read: `pert_id2moa.pkl` is built by [00_Build_intermediate_files.py](./00_Build_intermediate_files.py).

## Environment

The project environment is defined in `environment.yml`.

```bash
conda env create -f environment.yml
conda activate lincs-scgpt
```

Fine-tuning scGPT was performed on a GPU. Embedding extraction and nearest-neighbor calculation can also benefit from
GPU acceleration. For large LINCS datasets, nearest-neighbor calculation may require substantial memory depending on
`k`, batch size, and reference size.

## Typical workflow

### 1. Build the LINCS AnnData object

[00_Build_adata_from_LINCS.ipynb](./00_Build_adata_from_LINCS.ipynb) assembles an AnnData object from LINCS Level 3
matrices and associated metadata, and writes the four collections the later stages read: every profile, the filtered
profiles with the signature TAS in `obs['tas']` (the input of the fine-tuning), the high-quality subset and the
Level 5 signatures of the filtered list.

```bash
python 00_Build_intermediate_files.py \
  --compoundinfo ./Data/Metadata/compoundinfo_beta.txt \
  --output ./Data/Intermediate_files/pert_id2moa.pkl
```

### 2. Fine-tune scGPT

```bash
python 01_Fine_Tuning/finetune_scgpt_full_lincs.py \
  --adata-path ./Data/LINCS_2020_filtered.h5ad \
  --pretrained-model-dir ./01_Fine_Tuning/Models/scGPT_human \
  --output-dir ./01_Fine_Tuning/Results/full \
  --wandb-dir ./01_Fine_Tuning/Results/full/wandb \
  --epochs 20 --batch-size 32 --learning-rate 1e-4
```

Besides the checkpoint, the run directory holds the binned matrices and the 90/10 profile split. 

### 3. Extract embeddings

```bash
python 02_Obtain_Embeddings/obtain_embeddings.py \
  --adata-path ./Data/LINCS_2020_filtered.h5ad \
  --model-dir ./01_Fine_Tuning/Models/full_ft \
  --output-path ./Data/LINCS_2020_adata_scGPT_FT.h5ad \
  --batch-size 64 --compute-umap
```

Main output: an `.h5ad` file with `X_scGPT` in `.obsm`, keeping the 968 landmark genes of the scGPT vocabulary. The
pre-trained and HQ embedding files come from the same command with `Models/scGPT_human` or `Models/HQ_ft`.

The figures also read compound-only subsets and the GEx principal components, built by
[build_umap_adatas.py](./02_Obtain_Embeddings/build_umap_adatas.py), which recomputes the neighbour graph and the UMAP
on the representation given by `--use-rep`:

```bash
python 02_Obtain_Embeddings/build_umap_adatas.py --compounds-only \
  --input ./Data/LINCS_2020_adata_scGPT_FT.h5ad \
  --output ./Data/LINCS_2020_adata_cmp_scGPT_FT.h5ad

# GEx space: 50 principal components of the 968 genes, UMAP on them
python 02_Obtain_Embeddings/build_umap_adatas.py --use-rep X_pca --n-pcs 50 \
  --input ./Data/LINCS_2020_adata_scGPT_FT.h5ad \
  --output ./Data/LINCS_2020_adata_scGPT_FT_GEx.h5ad
```


### 4. Compute nearest-neighbor distances

```bash
python 03_Distance_Integration/NN_calculation.py \
  --ref-adata ./Data/LINCS_2020_adata_scGPT_FT.h5ad \
  --query-adata ./query_data.h5ad \
  --output-dir ./Results/NN_distances \
  --output-name nn_distances.h5 \
  --order-ref-name order_emb_ref.pkl \
  --order-query-name order_query.pkl \
  --k 1000 --batch-size 10 --use-gpu
```

Main outputs: an HDF5 file with neighbor `indices` and `distances`, and pickle files with the query and reference
profile order. Name the three outputs per search: every search writes into the same `Results/NN_distances/`, and the
defaults would overwrite each other.

The searches of section 5 run on subsets of the embedding file - the shRNA profiles, and the compound profiles split
by whether the compound has a mechanism - written by
[build_search_subsets.py](./02_Obtain_Embeddings/build_search_subsets.py):

```bash
python 02_Obtain_Embeddings/build_search_subsets.py \
  --input ./Data/LINCS_2020_adata_scGPT_FT.h5ad \
  --compoundinfo ./Data/Metadata/compoundinfo_beta.txt \
  --output-dir ./Data
```

### 5. Knowledge extraction

Use notebooks in:

- MoA voting and confidence summaries: [04_Knowledge_Extraction/MoA_inference.ipynb](./04_Knowledge_Extraction/MoA_inference.ipynb)
- compound-genetic perturbation similarity, and the target ranking against a shuffled-label null:
  [04_Knowledge_Extraction/Compound_genetic_similarity.ipynb](./04_Knowledge_Extraction/Compound_genetic_similarity.ipynb)

Both write the tables that Figure 4, Supplementary Figures 7 and 9 and Figures R1.3 and R3.8 read, and both load
cached nearest neighbours from `Results/NN_distances/`. The command that writes each cache is the commented block
above the cell that loads it.

### 6. Figures

The notebooks in [05_Figures/](./05_Figures/) draw one figure each and write their tables to `Results/<figure>/`. A
table is computed only when it is missing, so a notebook can be re-run panel by panel.

The compactness panels are measured over a random sample of 5,000 perturbations, which the seed alone does not pin,
so Figure 2 writes the profiles it drew to `Results/Figure2/panelC_sample.csv` and Supplementary Figure 1 and the
baselines notebook read that file. Run `05_Figures/Figure2.ipynb` first.

### 7. Baselines

[01_MLP_baselines_full_LINCS.ipynb](./06_Baselines/01_MLP_baselines_full_LINCS.ipynb) trains one arm per run, chosen
at the top with `DATASET` (`full` or `HQ`) and `INPUT` (`binned` or `log2`); the two runs with `DATASET = "full"`
write the files the figures read. The two masked-language-model arms are trained with one script, which differs
between them only in `--init`:

```bash
python 06_Baselines/02_scGPT_MLM_baseline.py --init pretrained
python 06_Baselines/02_scGPT_MLM_baseline.py --init random
```

[05_all_baselines_figures.ipynb](./06_Baselines/05_all_baselines_figures.ipynb) then compares every representation on
the same profiles, samples and statistics as the main figures.

TranSiGen is run on the shared consensus set from
[03_TranSiGen_shared_consensus.ipynb](./06_Baselines/03_TranSiGen_shared_consensus.ipynb).
[04_TranSiGen_panels.ipynb](./06_Baselines/04_TranSiGen_panels.ipynb).

### 8. Structured hold-outs

Build the fold tables once with `--make-splits-only` (RDKit is needed for the scaffold split), then fine-tune one
model per fold:

```bash
python 07_Holdouts/Annotation_finetuning_2026_CV_full_paperFT.py \
  --holdout pert_id \
  --adata-path ./Data/LINCS_2020_adata.h5ad \
  --cmp-info-path ./Data/Metadata/compoundinfo_beta.txt \
  --output-dir ./07_Holdouts/Results/CV_pert_holdout_full \
  --pretrained-model-dir ./01_Fine_Tuning/Models/scGPT_human \
  --fold 0 --epochs 20 --batch-size 32 --learning-rate 1e-4 --resume
```

The hold-outs are `pert_id`, `scaffold`, `cell_line`, `dose` and `profile`, with five folds each; one fold took about
four days on one RTX 3090 and peaked at 128 GiB of memory. Retrieval tables and classification metrics are then
computed per hold-out, and the notebooks of the folder summarize the folds and draw the panels:

```bash
python 07_Holdouts/analyze_cv_full.py --holdout pert_id            # all profiles
python 07_Holdouts/analyze_cv_full_hqprofiles.py --holdout pert_id # high-quality profiles
python 07_Holdouts/classify_cv_full.py --holdout pert_id
```

### 9. External datasets

[08_External_validation/sct384/](./08_External_validation/sct384/) builds the AnnData object of the 384-well dataset,
embeds it with the fine-tuned model (`embed_sct384.py`, GPU) and computes its connectivity with LINCS.
[08_External_validation/GSE51212/](./08_External_validation/GSE51212/) does the same for the bulk dataset.

## Response to reviewers

[09_Rebuttal/](./09_Rebuttal/) holds the analyses that appear only in the response to reviewers, one notebook per
figure of the response. Analyses that are also part of the paper live in the stage they belong to.

| Figure of the response | Code |
| --- | --- |
| R1.1 | `09_Rebuttal/FigureR1_1_MoA_inference_K_sensitivity.ipynb` |
| R1.2 | `09_Rebuttal/FigureR1_2_target_prioritization_K_sensitivity.ipynb` |
| R1.3 | `09_Rebuttal/FigureR1_3_benchmark_target_prioritization.ipynb` |
| R1.4 | `05_Figures/Supplementary/SupplementaryFigure11_compound_gene_associations.ipynb` |
| R2.1 | `09_Rebuttal/FigureR2_1_Level5_and_CMap_comparison.ipynb` |
| R2.2, R2.3 | `06_Baselines/05_all_baselines_figures.ipynb` |
| R2.4 | `09_Rebuttal/FigureR2_4a_retrieval_same_perturbation_exclusion.ipynb`, `FigureR2_4b_figure.ipynb` |
| R2.5 | `09_Rebuttal/FigureR2_5_plate_dose_and_time.ipynb` |
| R3.1-R3.7 | `07_Holdouts/` |
| R3.8 | `09_Rebuttal/FigureR3_8_multi_target_and_pathway.ipynb` |
| R3.9 | `08_External_validation/sct384/05_connectivity_FTmodel_FTcmp_DMSOcentred.ipynb` |
| R3.10 | `05_Figures/Supplementary/SupplementaryFigure16_external_GSE51212.ipynb` |
| R3.11 | `09_Rebuttal/FigureR3_11_full_vs_HQ_model.ipynb` |

## Credits

The fine-tuning pipeline is adapted from the `scGPT` tutorial workflow by the Bo Wang Lab:

- https://github.com/bowang-lab/scGPT

Please cite the original `scGPT` publication and this work when referring to embeddings or reusing this analysis.
```
Task-adapted biological foundation models uncover perturbation-centric representations
Elena Pareja-Lorente, Patrick Aloy
bioRxiv 2026.06.30.735584; doi: https://doi.org/10.64898/2026.06.30.735584
```