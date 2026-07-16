# HSS Labs

Hands-on labs for the Heliophysics Summer School.

| Lab | What it covers |
|---|---|
| [Self-Supervision](labs/self_similarity/) | Train SimSiam on unlabelled SDO/AIA tiles, then cluster the embeddings to see what it learned |
| [Lab 2](labs/lab2_template/) | *Placeholder — to be filled in* |

Plus [`hss_common/surya/`](hss_common/surya/), shared infrastructure for streaming
SDO data out of the public Surya archive — start with
[`notebooks/surya_data_quickstart.ipynb`](notebooks/surya_data_quickstart.ipynb).

## Setup

One environment covers every lab:

```bash
conda env create -f environment.yml
conda activate hss
```

On **HelioCloud**, build it into your user env directory so the kernel appears in
JupyterLab:

```bash
conda env create -f environment.yml -p ~/users_conda_envs/hss
```

then pick the **Python [conda env:hss]** kernel inside the notebook.

The self-supervision lab's clustering cells want RAPIDS (CUDA 12 only):

```bash
pip install -r requirements-gpu.txt
```

Skip it if you don't have a GPU — that lab has CPU fallbacks commented in beside
the RAPIDS imports.

## Running a lab

**Launch Jupyter from inside the lab's own folder**, or `cd` there first:

```bash
cd labs/self_similarity
jupyter lab
```

Each lab's modules sit next to its notebooks, and Jupyter automatically puts the
notebook's own directory on `sys.path` — so `from dataset import SDOTilesDataset`
just works, with no install step.

Shared code under `hss_common/` needs one bootstrap cell, which the notebooks that
use it already carry:

```python
import sys, pathlib
_root = next(p for p in pathlib.Path.cwd().parents if (p / "hss_common").is_dir())
sys.path.insert(0, str(_root))
```

## Data

Each lab documents its own data in its README; nothing large is committed here.

For the Surya archive specifically: it's a **public** S3 bucket, so no AWS account
or credentials are needed. But **every timestep is a ~592 MB download** (one file
holds all 13 channels at 4096×4096), and the cache never evicts. Point
`SURYA_CACHE_DIR` at a filesystem with room:

```bash
export SURYA_CACHE_DIR=/scratch/surya_cache
```

On a shared machine, point *everyone* at the same directory so each file is
fetched once rather than once per student.

## Layout

```
.
├── environment.yml                 # conda env `hss`, covers all labs
├── requirements.txt                # core deps (CPU-friendly)
├── requirements-gpu.txt            # RAPIDS extras, self-supervision lab only
│
├── hss_common/                     # shared code, importable from any lab
│   └── surya/                      # Surya S3 access: index, download+cache, Dataset
│
├── notebooks/
│   └── surya_data_quickstart.ipynb # pull a Surya timestep and plot all 13 channels
│
└── labs/
    ├── self_similarity/            # lab 1: notebooks + its own modules
    └── lab2_template/              # lab 2: placeholder
```

## Adding a lab

Copy `labs/lab2_template/` to `labs/<your_lab>/`, then fill in the README and the
notebook stubs. Keep a lab's modules beside its notebooks; anything two labs would
both use belongs in `hss_common/` instead.

## License

MIT — see [LICENSE](LICENSE).
