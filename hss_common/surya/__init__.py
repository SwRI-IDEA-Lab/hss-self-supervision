"""Stream and cache timesteps from the public Surya S3 archive.

    from hss_common.surya import SuryaDataset, load_index, match_dates

    ds = SuryaDataset(dates=["2014-11-09 08:00"], channels=["aia171", "hmi_m"])
    item = ds[0]                 # item["ts"] -> (2, 4096, 4096) float32, raw units
"""

from .dataset import CHANNELS, SuryaDataset
from .index import DEFAULT_TOLERANCE, INDEX_PATH, load_index, match_dates
from .s3 import BUCKET, cache_path, fetch, parse_s3_uri

__all__ = [
    "BUCKET",
    "CHANNELS",
    "DEFAULT_TOLERANCE",
    "INDEX_PATH",
    "SuryaDataset",
    "cache_path",
    "fetch",
    "load_index",
    "match_dates",
    "parse_s3_uri",
]
