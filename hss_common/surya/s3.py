"""
Anonymous access to the public Surya S3 bucket, with a local disk cache.

The bucket (``nasa-surya-bench``) is public, so no AWS credentials or profile
are needed: requests are signed with ``UNSIGNED``.

Every object is one timestep holding all 13 channels, and weighs ~592 MB.
Files are downloaded whole before being opened -- NetCDF/HDF5 needs random
seeks, which streaming reads cannot reliably serve.
"""

import functools
import hashlib
import os
import re
import urllib.request
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore import UNSIGNED
from botocore.config import Config as BotoConfig

BUCKET = "nasa-surya-bench"

# Defaults from the surya_workshop S3 benchmark sweep.
DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_PART_SIZE_MB = 64


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split ``s3://bucket/key`` into ``(bucket, key)``."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an S3 URI: {uri}")
    return uri[5:].split("/", 1)


@functools.lru_cache(maxsize=1)
def detect_ec2_region() -> str | None:
    """Return the region of the EC2 instance we're on, or None if we're not on one.

    Worth doing on HelioCloud: reading from the bucket's own region is much
    faster than crossing regions.
    """
    try:
        token_req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        with urllib.request.urlopen(token_req, timeout=1) as r:
            token = r.read().decode()
        region_req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/placement/region",
            headers={"X-aws-ec2-metadata-token": token},
        )
        with urllib.request.urlopen(region_req, timeout=1) as r:
            return r.read().decode()
    except Exception:
        return None


@functools.lru_cache(maxsize=4)
def get_client(anon: bool = True, max_concurrency: int = DEFAULT_MAX_CONCURRENCY):
    """Build (and cache) a boto3 S3 client.

    Args:
        anon: If True, sign requests as UNSIGNED -- the supported path for this
            public bucket. If False, fall back to boto3's usual credential chain.
        max_concurrency: Used to size the connection pool.
    """
    region = (
        os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or detect_ec2_region()
    )
    cfg = {
        "max_pool_connections": max(32, max_concurrency * 2),
        "retries": {"max_attempts": 10, "mode": "adaptive"},
    }
    if anon:
        cfg["signature_version"] = UNSIGNED
    return boto3.client("s3", region_name=region, config=BotoConfig(**cfg))


def cache_path(uri: str, cache_dir: str | os.PathLike) -> Path:
    """Local cache path for an S3 object.

    The name keeps the original filename (so the cache is browsable) and hashes
    the full bucket/key (so distinct objects can never collide).
    """
    bucket, key = parse_s3_uri(uri)
    base = os.path.basename(key) or "object"
    base_safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-") or "object"
    suffix = os.path.splitext(base_safe)[1] or ".nc"
    key_hash = hashlib.sha1(f"{bucket}/{key}".encode()).hexdigest()
    name = f"{bucket}__{key_hash}__{base_safe}"
    if not name.endswith(suffix):
        name += suffix
    return Path(cache_dir) / name


def fetch(
    uri: str,
    cache_dir: str | os.PathLike,
    anon: bool = True,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    part_size_mb: int = DEFAULT_PART_SIZE_MB,
) -> Path:
    """Return a local path for ``uri``, downloading it first if not already cached.

    The cache never expires and is never evicted -- budget ~592 MB per timestep.

    Downloads land on a temp name and are then atomically renamed into place, so
    an interrupted download can't leave a truncated file that later looks like a
    cache hit. The temp name includes the PID so concurrent DataLoader workers
    fetching the same object don't write over each other.
    """
    dest = cache_path(uri, cache_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest

    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.partial")
    transfer_cfg = TransferConfig(
        multipart_threshold=part_size_mb * 1024 * 1024,
        multipart_chunksize=part_size_mb * 1024 * 1024,
        max_concurrency=max_concurrency,
        use_threads=True,
        io_chunksize=1024 * 1024,
    )
    bucket, key = parse_s3_uri(uri)
    try:
        get_client(anon=anon, max_concurrency=max_concurrency).download_file(
            bucket, key, str(tmp), Config=transfer_cfg
        )
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest
