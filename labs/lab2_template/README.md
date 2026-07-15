# Lab 2 — TODO: title

> **This is a placeholder.** Rename this directory to something descriptive
> (e.g. `labs/flare_forecasting/`) and replace the TODOs below. The structure
> mirrors `labs/self_similarity/` so both labs feel the same to students.

TODO: one paragraph — what question does this lab explore, and what will
students have built by the end?

## Notebooks

Run them in order, from *inside this directory*:

| Notebook | What it does |
|---|---|
| `01_training.ipynb` | TODO |
| `02_exploration.ipynb` | TODO |

## Setup

See the [repo README](../../README.md) for the one-time environment setup. This
lab additionally needs:

- TODO: any extra dependencies (add them to the root `requirements.txt`)
- TODO: GPU required, or does it run on CPU?

## Data

TODO: where the data lives and how students get it.

If this lab uses SDO data from the Surya archive, the shared loader is already
built — see [`notebooks/surya_data_quickstart.ipynb`](../../notebooks/surya_data_quickstart.ipynb)
and import it with:

```python
from hss_common.surya import SuryaDataset
```

Note that each Surya timestep is a ~592 MB download, so plan the lab around a
small, fixed set of dates and point students at a shared `$SURYA_CACHE_DIR`.

## Layout

```
lab2_template/
├── README.md              # this file
├── dataset.py             # the lab's dataset
├── 01_training.ipynb
└── 02_exploration.ipynb
```

Modules in this folder import each other directly (`from dataset import
Lab2Dataset`) — Jupyter puts the notebook's own directory on `sys.path`. Shared
code under `hss_common/` needs the bootstrap cell at the top of each notebook.
