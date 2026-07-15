"""
A minimal PyTorch Dataset over the Surya archive.

Yields raw physical units straight from the NetCDF -- DN/s for AIA, Gauss for
HMI -- so samples can be plotted directly with sunpy's colormaps. Nothing is
normalized; feeding a Surya model would need the signum-log transform applied
on top.
"""

import os

import hdf5plugin  # noqa: F401  -- import registers HDF5 compression filters
import numpy as np
import xarray as xr
from torch.utils.data import Dataset

from .index import DEFAULT_TOLERANCE, INDEX_PATH, load_index, match_dates
from .s3 import fetch

#: The 13 channels in every Surya file, in the archive's own order.
CHANNELS = [
    "aia94", "aia131", "aia171", "aia193", "aia211", "aia304", "aia335", "aia1600",
    "hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "hmi_v",
]

_NO_CACHE_DIR = """\
SuryaDataset needs a cache directory: pass cache_dir=... or set $SURYA_CACHE_DIR.

Each timestep is a ~592 MB download that is kept on disk forever (no eviction),
so budget ~592 MB per unique timestep and pick a filesystem with room. On a
shared machine, point everyone at the same directory so each file is fetched
once. Example: cache_dir="/scratch/surya_cache"\
"""


class SuryaDataset(Dataset):
    """Pull Surya timesteps from S3 and yield them as arrays.

    Args:
        dates: Dates to pull, as a list/Series/DatetimeIndex or a path to a CSV
            with a date column. Each is matched to the nearest catalog timestep
            within ``tolerance``. If None, the whole catalog is used
            (615,533 timesteps -- you almost certainly want ``max_samples``).
        channels: Which channels to return, and in what order. Subsetting cuts
            memory but *not* download size: one file holds all 13 channels and
            is stored as a single chunk, so it is always fetched whole.
        cache_dir: Where downloads are kept. Defaults to $SURYA_CACHE_DIR.
        index_path: Catalog CSV; defaults to the one shipped with this package.
        tolerance: Largest accepted gap between a requested date and its match.
        date_column: Which CSV column holds the dates. Auto-detected if None.
        max_samples: Keep only the first N matched timesteps.
        anon: Use unsigned (credential-free) requests. The bucket is public, so
            this should stay True.
    """

    def __init__(
        self,
        dates=None,
        channels=CHANNELS,
        cache_dir=None,
        index_path=INDEX_PATH,
        tolerance: str = DEFAULT_TOLERANCE,
        date_column: str | None = None,
        max_samples: int | None = None,
        anon: bool = True,
    ):
        self.cache_dir = cache_dir or os.environ.get("SURYA_CACHE_DIR")
        if not self.cache_dir:
            raise ValueError(_NO_CACHE_DIR)

        self.channels = list(channels)
        self.anon = anon

        index = load_index(index_path)
        if dates is None:
            frame = index.reset_index()[["timestep", "path"]]
        else:
            frame = match_dates(
                index, dates, tolerance=tolerance, date_column=date_column
            )[["timestep", "path"]]
        if max_samples is not None:
            frame = frame.iloc[:max_samples]
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict:
        """Return one timestep.

        Returns:
            dict with ``ts`` -- a (C, H, W) float32 array of raw values, channels
            in the order given to the constructor -- plus the matched ``timestep``
            as an ISO string and the source ``path``.
        """
        row = self.frame.iloc[idx]
        local_path = fetch(row["path"], self.cache_dir, anon=self.anon)
        with xr.open_dataset(local_path, engine="h5netcdf", chunks=None, cache=False) as ds:
            ts = ds[self.channels].to_array().load().to_numpy()
        return {
            "ts": ts.astype(np.float32),
            "timestep": row["timestep"].isoformat(),
            "path": row["path"],
        }
