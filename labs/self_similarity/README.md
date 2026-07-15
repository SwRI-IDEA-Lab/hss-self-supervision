# Self-Supervision Lab

Learn representations of solar imagery *without labels*. Students train a
[SimSiam](https://arxiv.org/abs/2011.10566) model on tiles of SDO/AIA imagery,
where the only training signal is that two differently-augmented crops of the
same tile should embed to the same place. The lab then explores what the model
learned by clustering the embeddings — solar features (active regions, coronal
holes, quiet sun, filaments) separate out even though nothing was ever labelled.

## Notebooks

Run them in order, from *inside this directory* (`cd labs/self_similarity`):

| Notebook | What it does |
|---|---|
| `01_training.ipynb` | Builds the augmentation pipeline, trains SimSiam from scratch, visualizes the output |
| `02_exploration.ipynb` | Loads a pretrained checkpoint, embeds the tiles, clusters them with UMAP + HDBSCAN, and plots the clusters |

`02_exploration.ipynb` is committed **with its figures**, so you can read what it
produces without running it.

`train.py` is the same training run as `01_training.ipynb` as a plain script, for
long jobs outside Jupyter.

## Setup

See the [repo README](../../README.md) for the one-time environment setup.

**This lab wants a GPU.** The clustering cells import `cuml` (RAPIDS) for UMAP
and HDBSCAN, which needs CUDA 12 — install `requirements-gpu.txt`. On CPU, swap
in the fallbacks that sit commented out next to those imports:

```python
# from cuml import UMAP                    ->  from umap import UMAP
# from cuml.cluster.hdbscan import HDBSCAN ->  from sklearn.cluster import HDBSCAN
```

and set `DEVICE = 'cpu'`. Training on CPU is slow; prefer the pretrained
checkpoint in `02_exploration.ipynb`.

## Data

AIA 211/193/171 tiles, produced by the
[hits-sdo-packager](https://github.com/hits-sdo/hits-sdo-packager) and fetched
with the [hits-sdo-downloader](https://github.com/hits-sdo/hits-sdo-downloader).
The notebooks set `DATA_PATH` near the top — point it at wherever the tiles were
staged for your session. There is no download script; the data is staged
out-of-band.

The paths currently committed are from a HelioCloud run
(`/home/jovyan/scratch_space/...`) with a local-workstation alternate commented
out beside them. **Expect to edit these** — they refer to one person's scratch
space, not a shared read-only location.

`train.py` writes checkpoints to `CHECKPOINT_DIR`; keep that pointed at `runs/`
(gitignored) or somewhere outside the repo.

## Layout

```
self_similarity/
├── README.md
├── augmentation.py        # the augmentations themselves
├── augmentation_list.py   # randomized sampling of augmentation parameters
├── dataset.py             # SDOTilesDataset -- globs jpg tiles, augments them
├── image_utils.py         # tile reading + stitching helpers
├── train.py               # 01_training.ipynb as a script
├── 01_training.ipynb
└── 02_exploration.ipynb
```

Modules here import each other directly (`from dataset import SDOTilesDataset`)
— Jupyter puts the notebook's own directory on `sys.path`, so this works with no
setup as long as you launch Jupyter from, or `cd` into, this folder.
