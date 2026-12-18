# %%
"""
scGPT trained on full LINCS with scGPT's masked-value loss, from random or pretrained weights.

Two matched arms that differ only in --init: 'random' loads no weights, 'pretrained' loads every
shape-matching tensor of scGPT_human (only the classification head stays random). Both arms train
with scGPT's own objective: 40% of each profile's gene values are masked per batch and the loss is
the masked MSE on them plus the cross-entropy on pert_id. Validation, model selection (validation
cross-entropy) and embeddings use unmasked profiles.

Everything else follows 01_Fine_Tuning/finetune_scgpt_full_lincs.py on all 3,025,700 profiles:
labels, binned matrices, split and training order are read from the fine-tuning run, Adam lr 1e-4
eps 1e-4, StepLR x0.9 per epoch, 20 epochs, batch 32, no shuffling, fp16, gradient clipping 1.0.

Writes a model directory (best_model.pt, args.json, vocab.json), training_history.csv,
val_metrics.json and LINCS_2020_adata_full_scGPT_<init>_mlm.h5ad with the embedding in
.obsm["X_scGPT"] and obs["split"].

Usage: python 02_scGPT_MLM_baseline.py --init {random,pretrained} [--seed 0] [--resume]
"""
import argparse
import gc
import json
import math
import os
import pickle
import re
import shutil
import time
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

import scgpt as scg
from scgpt.loss import masked_mse_loss
from scgpt.model import TransformerModel
from scgpt.tokenizer import tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed

os.environ["KMP_WARNINGS"] = "off"
warnings.filterwarnings("ignore")

PRETRAINED_DIR = Path("../01_Fine_Tuning/Models/scGPT_human")
H5AD_FULL = Path("../Data/LINCS_2020_adata.h5ad")
SPLIT_DIR = Path("../01_Fine_Tuning/Results/full")
BASE_OUT = Path("Results")

parser = argparse.ArgumentParser(description="scGPT, FT recipe + masked-value loss, full LINCS, random or pretrained init")
parser.add_argument("--init", choices=["random", "pretrained"], required=True)
parser.add_argument("--seed", type=int, default=0, help="training seed (FT: 0)")
parser.add_argument("--mask_ratio", type=float, default=0.4, help="fraction of gene values masked per profile")
parser.add_argument("--guard_epoch", type=int, default=2,
                    help="0 disables the collapse guard (full epochs are 6.5x the HQ ones: 2 full ~ 13 HQ epochs)")
parser.add_argument("--out_dir", type=str, default=None)
parser.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt if it exists")
parser.add_argument("--smoke", action="store_true", help="tiny subset, 2 epochs: pipeline check only")
args = parser.parse_args()

# Fixed: identical to the full fine-tuning run
EPOCHS = 20
LR = 1e-4
ADAM_EPS = 1e-4          # FT: 1e-4 if amp else 1e-8
SCHEDULE_RATIO = 0.9     # StepLR gamma, stepped once per epoch
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 32     # FT: eval_batch_size = batch_size
GRAD_CLIP = 1.0
N_BINS = 51
MAX_SEQ_LEN = 1000
PAD_TOKEN = "<pad>"
SPECIAL_TOKENS = [PAD_TOKEN, "<cls>", "<eoc>"]
PAD_VALUE = -2
MASK_VALUE = -1          # FT: mask_value = -1
DROPOUT = 0.2
NLAYERS_CLS = 3
AMP = True
LOG_INTERVAL = 500
SPREAD_INTERVAL = 10000  # batches between <cls>-spread checks (~85k batches per epoch)
N_SPREAD = 1024          # fixed validation profiles for the embedding-collapse check
N_VAL_MLM = 4096         # validation profiles for the masked-value loss (fixed mask)
N_AGREE = 20000          # profiles for the embed_data vs training-format agreement check
EXPORT_CHUNK = 200000    # profiles per embed_data call

if args.smoke:
    EPOCHS, args.guard_epoch = 2, 0
out_dir = Path(args.out_dir) if args.out_dir else (
    BASE_OUT / f"scgpt_full_{args.init}_mlm_seed{args.seed}{'_smoke' if args.smoke else ''}"
)
out_dir.mkdir(parents=True, exist_ok=True)

logger = scg.logger
scg.utils.add_file_handler(logger, out_dir / "run.log")
set_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "a GPU is required (flash attention + fp16)"
logger.info(f"args: {vars(args)}")
logger.info(f"out_dir: {out_dir} | GPU: {torch.cuda.get_device_name(0)}")

# Validation loss per epoch of the full fine-tuning run, logged next to this run's for monitoring
ft_val_loss = {}
if (SPLIT_DIR / "run.log").exists():
    for line in open(SPLIT_DIR / "run.log"):
        m = re.search(r"end of epoch\s+(\d+) .*valid loss/mse ([\d.]+)", line)
        if m:
            ft_val_loss[int(m.group(1))] = float(m.group(2))
logger.info(f"full FT validation loss parsed for {len(ft_val_loss)} epochs")

# %% Data: same AnnData, labels, gene filtering, binned matrices and split as the full FT run.
#    Only obs/var are loaded; the level-3 matrix stays on disk (read by row for the checks and the export).
backed = ad.read_h5ad(H5AD_FULL, backed="r")
obs_out, var_all = backed.obs.copy(), backed.var.copy()
backed.file.close()
del backed
n_obs = len(obs_out)
all_genes = var_all["gene_name"].astype(str).tolist()

pert_cat = obs_out["pert_id"].astype("category")
drug_labels = pert_cat.cat.codes.values.astype(np.int64)
n_cls = len(pert_cat.cat.categories)
sig_id_ix = pd.Series(obs_out.index, index=obs_out.index).astype("category").cat.codes.values


def load_split(name):
    return np.asarray(pickle.load(open(SPLIT_DIR / name, "rb")))


assert len(drug_labels) == len(load_split("drug_labels.pkl")), "profile count differs from the FT run"
assert (drug_labels == load_split("drug_labels.pkl")).all(), "pert_id codes differ from the FT run"
assert (sig_id_ix == load_split("sig_id_labels.pkl")).all(), "sig_id codes differ from the FT run"

# train/valid_sig_id.pkl hold sig_id codes, in the row order of train/valid_data.pkl
code2row = pd.Series(np.arange(n_obs), index=sig_id_ix)
train_rows_full = code2row.loc[load_split("train_sig_id.pkl")].values
val_rows_full = code2row.loc[load_split("valid_sig_id.pkl")].values
assert len(np.intersect1d(train_rows_full, val_rows_full)) == 0
assert len(train_rows_full) + len(val_rows_full) == n_obs
assert (drug_labels[train_rows_full] == load_split("train_drug_labels.pkl")).all()
assert (drug_labels[val_rows_full] == load_split("valid_drug_labels.pkl")).all()

vocab = GeneVocab.from_file(PRETRAINED_DIR / "vocab.json")
for s in SPECIAL_TOKENS:
    if s not in vocab:
        vocab.append_token(s)
shutil.copy(PRETRAINED_DIR / "vocab.json", out_dir / "vocab.json")
shutil.copy(PRETRAINED_DIR / "args.json", out_dir / "args.json")  # out_dir becomes a model dir
with open(PRETRAINED_DIR / "args.json") as f:
    model_configs = json.load(f)

gene_cols = np.flatnonzero([g in vocab for g in all_genes])     # columns of the level-3 matrix kept by the FT
genes = [all_genes[i] for i in gene_cols]
vocab.set_default_index(vocab[PAD_TOKEN])
gene_ids = np.array(vocab(genes), dtype=int)
pad_id = vocab[PAD_TOKEN]
logger.info(f"{n_obs:,} profiles | {len(genes)} genes in vocab | {n_cls:,} classes")

# Binned matrices exactly as the FT model saw them (binning ties are broken at random, so
# re-binning would give a slightly different input), put back in AnnData row order
binned = np.empty((n_obs, len(genes)), dtype=np.float32)
for rows, name in ((train_rows_full, "train_data.pkl"), (val_rows_full, "valid_data.pkl")):
    tmp = pickle.load(open(SPLIT_DIR / name, "rb"))
    assert tmp.shape == (len(rows), len(genes)), f"{name}: {tmp.shape}"
    binned[rows] = tmp
    del tmp
    gc.collect()

# Sanity: each binned row must be the per-profile quantile binning of the same profile's GEx (FT clipped negatives)
check_rows = np.sort(np.random.default_rng(0).choice(n_obs, 200, replace=False))
with h5py.File(H5AD_FULL, "r") as f:
    gex = np.maximum(f["X"][check_rows][:, gene_cols], 0)
rho = np.array([spearmanr(binned[r], x).correlation for r, x in zip(check_rows, gex)])
logger.info(f"binned vs GEx Spearman over 200 rows: median {np.median(rho):.4f}, min {rho.min():.4f}")
assert np.median(rho) > 0.99, "binned rows do not match the GEx rows: row mapping is wrong"

train_rows, val_rows = train_rows_full, val_rows_full  # train order = FT training order (no shuffling)
if args.smoke:
    rng_smoke = np.random.default_rng(args.seed)
    train_rows = rng_smoke.choice(train_rows_full, 4096, replace=False)
    val_rows = rng_smoke.choice(val_rows_full, 1024, replace=False)
y_train, y_val = drug_labels[train_rows], drug_labels[val_rows]

# A model that ignores its input cannot go below this validation loss
class_counts = np.bincount(y_train, minlength=n_cls) + 0.5
prior_ce = float(-np.log(class_counts / class_counts.sum())[y_val].mean())
logger.info(
    f"train {len(train_rows):,} | valid {len(val_rows):,} | loss at uniform output ln({n_cls}) = "
    f"{math.log(n_cls):.3f} | class-prior loss on validation = {prior_ce:.3f}"
)


def tokenize(rows):
    tok = tokenize_and_pad_batch(
        binned[rows], gene_ids, max_len=MAX_SEQ_LEN, vocab=vocab, pad_token=PAD_TOKEN,
        pad_value=PAD_VALUE, append_cls=True, include_zero_gene=False,
    )
    return {"gene_ids": tok["genes"], "values": tok["values"].float(),
            "labels": torch.from_numpy(drug_labels[rows]).long()}


val_spread = tokenize(val_rows[:N_SPREAD])
g_spread, v_spread = val_spread["gene_ids"], val_spread["values"]


def mask_values(v, generator=None):
    """scGPT masked-value input: a fraction mask_ratio of the gene values (never <cls> or padding) -> MASK_VALUE."""
    m = torch.rand(v.shape, device=v.device, generator=generator) < args.mask_ratio
    m[:, 0] = False
    m &= v.ne(PAD_VALUE)
    return v.masked_fill(m, MASK_VALUE), m


# Fixed validation mask, so the masked-value loss is comparable across epochs
n_val_mlm = min(N_VAL_MLM, len(val_rows))
val_mlm = tokenize(val_rows[:n_val_mlm])
g_val_mlm, t_val_mlm = val_mlm["gene_ids"], val_mlm["values"]
v_val_mlm, m_val_mlm = mask_values(t_val_mlm, torch.Generator().manual_seed(0))

# Reference for the masked-value loss: predict each gene's mean training bin (gene identity only, no context)
bin_sum = np.zeros(len(genes))
for s in range(0, len(train_rows), 200000):
    bin_sum += binned[np.sort(train_rows[s:s + 200000])].sum(0, dtype=np.float64)
gene_mean = torch.zeros(len(vocab))
gene_mean[torch.from_numpy(gene_ids)] = torch.from_numpy(bin_sum / len(train_rows)).float()
mse_gene_mean = float(((gene_mean[g_val_mlm] - t_val_mlm)[m_val_mlm] ** 2).mean())
mse_const = float(((t_val_mlm[m_val_mlm] - t_val_mlm[m_val_mlm].mean()) ** 2).mean())
logger.info(f"masked-value loss references on validation: constant {mse_const:.2f} | "
            f"per-gene mean bin {mse_gene_mean:.2f} (below this = the model uses the other genes)")


class RowDataset(Dataset):
    """AnnData rows; batches are tokenized by the collate function (same tokens as tokenizing all rows at once)."""
    def __init__(self, rows):
        self.rows = np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


NUM_WORKERS = min(len(os.sched_getaffinity(0)), BATCH_SIZE // 2)  # as the FT's prepare_dataloader


def collate_rows(batch):
    return tokenize(np.asarray(batch))


def make_loader(rows, batch_size):
    return DataLoader(RowDataset(rows), batch_size=batch_size, shuffle=False, drop_last=False,
                      num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate_rows)


# %% Model: the FT architecture; the init is the only difference between the two arms
model = TransformerModel(
    len(vocab),
    model_configs["embsize"],
    model_configs["nheads"],
    model_configs["d_hid"],
    model_configs["nlayers"],
    nlayers_cls=NLAYERS_CLS,
    n_cls=n_cls,
    vocab=vocab,
    dropout=DROPOUT,
    pad_token=PAD_TOKEN,
    pad_value=PAD_VALUE,
    do_mvc=False,
    do_dab=False,
    use_batch_labels=False,
    domain_spec_batchnorm=False,
    input_emb_style="continuous",
    n_input_bins=N_BINS,
    cell_emb_style="cls",
    mvc_decoder_style="inner product",
    ecs_threshold=0.0,
    explicit_zero_prob=False,
    use_fast_transformer=True,
    fast_transformer_backend="flash",
    pre_norm=False,
)
if args.init == "pretrained":
    # The FT's strict load fails (no ClsDecoder in the checkpoint) and falls back to every shape-matching tensor
    pretrained = torch.load(PRETRAINED_DIR / "best_model.pt", map_location="cpu")
    model_dict = model.state_dict()
    loadable = {k: v for k, v in pretrained.items() if k in model_dict and v.shape == model_dict[k].shape}
    model_dict.update(loadable)
    model.load_state_dict(model_dict)
    logger.info(f"pretrained init: loaded {len(loadable)}/{len(model_dict)} tensors; "
                f"random: {sorted(set(model_dict) - set(loadable))}")
    del pretrained, model_dict, loadable
else:
    logger.info("random init: no pretrained weights loaded")
model.to(device)
n_params = sum(p.numel() for p in model.parameters())
logger.info(f"params: {n_params:,}")

optimizer = torch.optim.Adam(model.parameters(), lr=LR, eps=ADAM_EPS)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=SCHEDULE_RATIO)
scaler = torch.cuda.amp.GradScaler(enabled=AMP)
criterion_cls = nn.CrossEntropyLoss()
logger.info(f"FT recipe: Adam lr {LR:g} eps {ADAM_EPS:g} | StepLR x{SCHEDULE_RATIO} per epoch | {EPOCHS} epochs | "
            f"batch {BATCH_SIZE}, fixed order | {math.ceil(len(train_rows) / BATCH_SIZE):,} steps/epoch | "
            f"loss = masked MSE ({args.mask_ratio:.0%} of gene values masked) + CE")


def forward(g, v, cls=True):
    return model(g, v, src_key_padding_mask=g.eq(pad_id), batch_labels=None,
                 CLS=cls, CCE=False, MVC=False, ECS=False, do_sample=False)


@torch.no_grad()
def cls_embeddings(g_all, v_all, batch_size):
    """<cls> output of the transformer (= cell_emb for cell_emb_style 'cls'), unnormalised."""
    model.eval()
    out = []
    for s in range(0, len(g_all), batch_size):
        g, v = g_all[s:s + batch_size].to(device), v_all[s:s + batch_size].to(device)
        with torch.cuda.amp.autocast(enabled=AMP):
            out.append(model._encode(g, v, src_key_padding_mask=g.eq(pad_id), batch_labels=None)[:, 0, :].float().cpu())
    return torch.cat(out).numpy()


def embedding_spread(emb):
    """Relative spread ||e_i - mean|| / ||mean|| (random init ~1e-3, pretrained ~0.2 before training), mean pairwise
    cosine (1 = collapsed) and participation ratio of the centred embedding (effective number of dimensions)."""
    emb = emb.astype(np.float64)
    mu = emb.mean(0)
    rel = float(np.linalg.norm(emb - mu, axis=1).mean() / max(np.linalg.norm(mu), 1e-30))
    e = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    n, s = len(e), e.sum(0)
    mean_cos = float((s @ s - n) / (n * (n - 1)))
    ev = np.clip(np.linalg.eigvalsh(np.cov(emb - mu, rowvar=False)), 0, None)
    return rel, mean_cos, float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30))


def log_spread(tag):
    rel, mean_cos, pr = embedding_spread(cls_embeddings(g_spread, v_spread, EVAL_BATCH_SIZE))
    logger.info(f"[{tag}] <cls> over {len(g_spread)} validation profiles: relative spread {rel:.2e} | "
                f"mean pairwise cosine {mean_cos:.6f} | participation ratio {pr:.1f}")
    return rel, mean_cos, pr


@torch.no_grad()
def evaluate(rows):
    """Classification on unmasked profiles (model selection, as the FT)."""
    model.eval()
    losses, top10 = [], []
    for b in make_loader(rows, EVAL_BATCH_SIZE):
        g, v, y = b["gene_ids"].to(device), b["values"].to(device), b["labels"].to(device)
        with torch.cuda.amp.autocast(enabled=AMP):
            logits = forward(g, v)["cls_output"].float()
        losses.append(F.cross_entropy(logits, y, reduction="none").cpu())
        top10.append(logits.topk(10, dim=1).indices.cpu())
    return torch.cat(losses).numpy(), torch.cat(top10).numpy()


@torch.no_grad()
def evaluate_mlm():
    """Masked-value MSE on n_val_mlm validation profiles with a fixed mask."""
    model.eval()
    sse, n = 0.0, 0
    for s in range(0, n_val_mlm, EVAL_BATCH_SIZE):
        g = g_val_mlm[s:s + EVAL_BATCH_SIZE].to(device)
        v, t, m = (x[s:s + EVAL_BATCH_SIZE].to(device) for x in (v_val_mlm, t_val_mlm, m_val_mlm))
        with torch.cuda.amp.autocast(enabled=AMP):
            pred = forward(g, v, cls=False)["mlm_output"].float()
        sse += float(((pred - t)[m] ** 2).sum())
        n += int(m.sum())
    return sse / n


# %% Train (the FT's train loop + the masked-value term: zero_grad, scaled backward, unscale, clip, step;
#    StepLR after each epoch)
history, start_epoch, global_step, done = [], 1, 0, False
best_val_loss, best_epoch = float("inf"), 0
ckpt_path = out_dir / "last.pt"
if args.resume and ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"])
    start_epoch, global_step, done = ck["epoch"] + 1, ck["global_step"], ck["done"]
    best_val_loss, best_epoch, history = ck["best_val_loss"], ck["best_epoch"], ck["history"]
    logger.info(f"resumed from {ckpt_path}: epoch {ck['epoch']} finished, done={done}")
else:
    log_spread("step 0")
    logger.info(f"[step 0] validation masked-value MSE {evaluate_mlm():.2f}")

for epoch in range(start_epoch, EPOCHS + 1):
    if done:
        break
    t0 = time.time()
    model.train()
    loader = make_loader(train_rows, BATCH_SIZE)
    ep = dict(cls=0.0, mlm=0.0, acc=0.0, gn=0.0, n=0, n_gn=0)
    win, t_win = dict(ep), time.time()
    for i, b in enumerate(loader, 1):
        g, v, y = (b[k].to(device, non_blocking=True) for k in ("gene_ids", "values", "labels"))
        v_in, masked = mask_values(v)
        with torch.cuda.amp.autocast(enabled=AMP):
            out = forward(g, v_in)
            loss_cls = criterion_cls(out["cls_output"], y)
            loss_mlm = masked_mse_loss(out["mlm_output"], v, masked)
            loss = loss_mlm + loss_cls
        model.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=False))
        scaler.step(optimizer)
        scaler.update()
        global_step += 1

        acc = (out["cls_output"].argmax(1) == y).float().mean().item()
        for d in (ep, win):
            d["cls"] += loss_cls.item()
            d["mlm"] += loss_mlm.item()
            d["acc"] += acc
            d["n"] += 1
            if math.isfinite(gn):  # non-finite = fp16 overflow, step skipped by the scaler
                d["gn"] += gn
                d["n_gn"] += 1
        if i % LOG_INTERVAL == 0 or i == len(loader):
            logger.info(
                f"| epoch {epoch:3d} | {i:5d}/{len(loader):5d} batches | step {global_step:7d} | "
                f"lr {scheduler.get_last_lr()[0]:.2e} | ms/batch {(time.time() - t_win) * 1000 / win['n']:5.1f} | "
                f"CE {win['cls'] / win['n']:.3f} (class prior {prior_ce:.3f}) | masked MSE {win['mlm'] / win['n']:.2f} "
                f"(gene mean {mse_gene_mean:.2f}) | acc {win['acc'] / win['n']:.3f} | "
                f"grad norm {win['gn'] / max(win['n_gn'], 1):.3f}"
            )
            win, t_win = dict(cls=0.0, mlm=0.0, acc=0.0, gn=0.0, n=0, n_gn=0), time.time()
        if i % SPREAD_INTERVAL == 0:
            log_spread(f"step {global_step}")
            model.train()

    losses, top10 = evaluate(val_rows)
    val_mlm_mse = evaluate_mlm()
    pred = top10[:, 0]
    rel, mean_cos, pr = embedding_spread(cls_embeddings(g_spread, v_spread, EVAL_BATCH_SIZE))
    row = dict(
        epoch=epoch, global_step=global_step, lr=scheduler.get_last_lr()[0],
        train_ce=ep["cls"] / ep["n"], train_mlm_mse=ep["mlm"] / ep["n"], train_acc=ep["acc"] / ep["n"],
        grad_norm=ep["gn"] / max(ep["n_gn"], 1), skipped_steps=ep["n"] - ep["n_gn"],
        val_loss=float(losses.mean()), ft_val_loss=ft_val_loss.get(epoch, float("nan")),
        val_mlm_mse=val_mlm_mse, val_acc=float((pred == y_val).mean()),
        val_top5=float((top10[:, :5] == y_val[:, None]).any(1).mean()),
        val_top10=float((top10 == y_val[:, None]).any(1).mean()),
        n_distinct_pred=int(len(np.unique(pred))), frac_top_pred=float(np.bincount(pred).max() / len(pred)),
        emb_rel_spread=rel, emb_mean_cos=mean_cos, emb_participation_ratio=pr, time_s=time.time() - t0,
    )
    history.append(row)
    logger.info("-" * 89)
    logger.info(
        f"| end of epoch {epoch:3d} | {row['time_s']:.0f}s | train CE {row['train_ce']:.4f} MSE {row['train_mlm_mse']:.2f} "
        f"acc {row['train_acc']:.4f} | valid CE {row['val_loss']:.4f} (full FT {row['ft_val_loss']:.4f}, class prior "
        f"{prior_ce:.3f}) acc {row['val_acc']:.4f} top10 {row['val_top10']:.4f} | valid masked MSE {val_mlm_mse:.2f} "
        f"(gene mean {mse_gene_mean:.2f}) | {row['n_distinct_pred']:,} classes predicted | <cls> spread {rel:.2e}, "
        f"mean cos {mean_cos:.4f}, PR {pr:.1f}"
    )
    if row["val_loss"] < best_val_loss:
        best_val_loss, best_epoch = row["val_loss"], epoch
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "best_model.pt")
        logger.info(f"best model so far (valid CE {best_val_loss:.4f})")
    logger.info("-" * 89)
    scheduler.step()

    done = epoch == EPOCHS
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                    epoch=epoch, global_step=global_step, done=done, best_val_loss=best_val_loss,
                    best_epoch=best_epoch, history=history), ckpt_path)

    if args.guard_epoch and epoch == args.guard_epoch and (
        best_val_loss > prior_ce - 0.1 or row["n_distinct_pred"] <= 10
    ):
        raise RuntimeError(
            f"COLLAPSE after {epoch} epochs: best valid CE {best_val_loss:.4f} vs class prior {prior_ce:.4f} "
            f"(full FT at this epoch: {row['ft_val_loss']:.4f}), {row['n_distinct_pred']} classes predicted, "
            f"<cls> spread {rel:.2e}, valid masked MSE {val_mlm_mse:.2f} (gene mean {mse_gene_mean:.2f}). "
            "--resume continues training past the guard."
        )

# %% Validation metrics of the best checkpoint (same metrics as the HQ arms)
model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location="cpu"))
losses, top10 = evaluate(val_rows)
pred = top10[:, 0]
n_distinct = int(len(np.unique(pred)))
metrics = {
    "model": f"scGPT ({args.init} init), full-LINCS FT recipe + masked-value loss (mask {args.mask_ratio}), input=binned",
    "init": f"{args.init}_mlm",
    "dataset": "full LINCS (LINCS_2020_adata.h5ad)",
    "seed": args.seed,
    "best_epoch": int(best_epoch),
    "epochs_run": len(history),
    "val_loss": float(losses.mean()),
    "ft_val_loss_same_epoch": ft_val_loss.get(int(best_epoch), float("nan")),
    "class_prior_loss": prior_ce,
    "val_mlm_mse": evaluate_mlm(),
    "mlm_mse_gene_mean_reference": mse_gene_mean,
    "accuracy": accuracy_score(y_val, pred),
    "balanced_accuracy": balanced_accuracy_score(y_val, pred),
    "macro_f1": f1_score(y_val, pred, labels=np.unique(y_val), average="macro", zero_division=0),
    "top5_accuracy": float((top10[:, :5] == y_val[:, None]).any(1).mean()),
    "top10_accuracy": float((top10 == y_val[:, None]).any(1).mean()),
    "n_distinct_pred": n_distinct,
    "collapsed": bool(n_distinct <= 10 or losses.mean() > prior_ce - 0.1),
    "n_params": n_params,
    "split_dir": str(SPLIT_DIR),
    "args": vars(args),
}
with open(out_dir / "val_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
np.save(out_dir / "val_top10.npy", top10)
np.save(out_dir / "val_rows.npy", val_rows)
for k in ("best_epoch", "val_loss", "ft_val_loss_same_epoch", "val_mlm_mse", "accuracy", "balanced_accuracy",
          "macro_f1", "top5_accuracy", "top10_accuracy", "collapsed"):
    logger.info(f"val {k}: {metrics[k]}")

# %% Embeddings for all profiles (unmasked), in AnnData row order
export_rows = np.arange(n_obs)
if args.smoke:
    export_rows = np.sort(np.concatenate([train_rows[:1024], val_rows[:1024]]))

# (a) Training input format (the FT binned matrix, <cls> value 0), on a sample: for the agreement check only
agree_pos = np.sort(np.random.default_rng(0).choice(len(export_rows), min(N_AGREE, len(export_rows)), replace=False))
tok = tokenize(export_rows[agree_pos])
emb_train_fmt = cls_embeddings(tok["gene_ids"], tok["values"], EVAL_BATCH_SIZE).astype(np.float32)
del tok

# (b) The embedding pipeline of 02_Obtain_Embeddings/obtain_embeddings.py, in chunks:
#     scg.tasks.embed_data re-bins the level-3 GEx, puts pad_value at <cls> and L2-normalises
model.cpu()
torch.cuda.empty_cache()
var_df = pd.DataFrame({"gene_name": all_genes}, index=all_genes)
emb = np.empty((len(export_rows), model_configs["embsize"]), dtype=np.float32)
for s in range(0, len(export_rows), EXPORT_CHUNK):
    rows = export_rows[s:s + EXPORT_CHUNK]
    with h5py.File(H5AD_FULL, "r") as f:
        contiguous = rows[-1] - rows[0] + 1 == len(rows)
        x = f["X"][rows[0]:rows[-1] + 1] if contiguous else f["X"][rows]
    chunk = AnnData(X=np.asarray(x, dtype=np.float32), var=var_df.copy())
    emb[s:s + len(rows)] = np.asarray(scg.tasks.embed_data(chunk, out_dir, gene_col="gene_name", batch_size=64,
                                                           return_new_adata=True).X, dtype=np.float32)
    logger.info(f"embed_data: {s + len(rows):,}/{len(export_rows):,} profiles")
    del x, chunk
    gc.collect()

e1 = emb_train_fmt / np.clip(np.linalg.norm(emb_train_fmt, axis=1, keepdims=True), 1e-12, None)
agree = (e1 * emb[agree_pos]).sum(1)
logger.info(f"embed_data vs training-format embedding over {len(agree_pos):,} profiles, per-profile cosine: "
            f"median {np.median(agree):.4f}, 5th percentile {np.percentile(agree, 5):.4f}")
rel, mean_cos, pr = embedding_spread(emb[np.random.default_rng(0).choice(len(emb), min(len(emb), 5000), replace=False)])
logger.info(f"exported embedding: mean pairwise cosine {mean_cos:.4f} | participation ratio {pr:.1f}")

split = np.full(n_obs, "train", dtype=object)
split[val_rows_full] = "valid"
obs_e = obs_out.iloc[export_rows].copy()
obs_e["split"] = pd.Categorical(split[export_rows])
adata_emb = AnnData(X=emb, obs=obs_e)
adata_emb.obsm["X_scGPT"] = emb
adata_emb.uns["config_json"] = json.dumps({**metrics, "emb_mean_cos": mean_cos, "emb_participation_ratio": pr}, default=str)
h5ad_path = out_dir / f"LINCS_2020_adata_full_scGPT_{args.init}_mlm.h5ad"
adata_emb.write_h5ad(h5ad_path)
logger.info(f"saved {h5ad_path} {emb.shape}")
logger.info(f"run done -> {out_dir}")
