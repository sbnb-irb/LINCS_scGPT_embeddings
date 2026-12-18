# IMPORT NEEDED PACKAGES 
import scanpy as sc
import scgpt as scg

# Same as 02_Obtain_Embeddings/obtain_embeddings.py, for the 384-well SCT data (00_build_adata_sct384.ipynb)
root_ext = 'data/'
model_dir = '../../01_Fine_Tuning/Models/full_ft/'
gene_col = "gene_name"

adata_external = sc.read(root_ext + 'sct384_zeroimp.h5ad') ## Data

ref_embed_adata = scg.tasks.embed_data(
    adata_external,
    model_dir,
    gene_col=gene_col,
    batch_size=64,
)

ref_embed_adata.write_h5ad(root_ext + 'sct384_zeroimp_FT.h5ad')
