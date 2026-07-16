"""
The Surya catalog: which timesteps exist in the bucket, and how to line your own
dates up against them.

The catalog runs from 2010-05-13 to 2024-12-31 on a strict 12-minute cadence.
Not every slot has data, so rows carry a ``present`` flag; ``load_index`` drops
the empty ones by default.
"""

from pathlib import Path

import pandas as pd

INDEX_PATH = Path(__file__).parent / "indices" / "surya_aws_s3_full_index.csv.gz"

# Half the 12-minute cadence: with direction="nearest" this always resolves to
# the genuinely closest frame, and never silently reaches past it.
DEFAULT_TOLERANCE = "6min"


def load_index(path=INDEX_PATH, present_only: bool = True) -> pd.DataFrame:
    """Load the Surya catalog, indexed by timestep and sorted.

    Args:
        path: Catalog CSV. Gzipped is fine -- pandas handles it transparently.
        present_only: Drop cadence slots that have no data in the bucket.

    Returns:
        DataFrame indexed by ``timestep`` with columns ``path`` and ``present``.
    """
    df = pd.read_csv(path)
    df["timestep"] = pd.to_datetime(df["timestep"])
    if present_only:
        df = df[df["present"] == 1]
    return df.set_index("timestep").sort_index()


def _coerce_dates(dates, date_column: str | None) -> pd.DatetimeIndex:
    """Turn any accepted ``dates`` form into a DatetimeIndex."""
    if isinstance(dates, (str, Path)):
        df = pd.read_csv(dates)
        if date_column is None:
            date_column = _guess_date_column(df)
        if date_column not in df.columns:
            raise ValueError(
                f"Column {date_column!r} not in {dates}. Available: {list(df.columns)}"
            )
        dates = df[date_column]
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates))))


def _guess_date_column(df: pd.DataFrame) -> str:
    """First column that parses as datetimes."""
    for col in df.columns:
        try:
            pd.to_datetime(df[col])
            return col
        except (ValueError, TypeError):
            continue
    raise ValueError(
        f"No date-like column found in {list(df.columns)}; pass date_column=..."
    )


def match_dates(
    index: pd.DataFrame,
    dates,
    tolerance: str = DEFAULT_TOLERANCE,
    direction: str = "nearest",
    date_column: str | None = None,
) -> pd.DataFrame:
    """Intersect a set of prescribed dates with the Surya catalog.

    Each requested date is matched to the closest catalog timestep within
    ``tolerance``; requests with no match in range are dropped.

    Args:
        index: Catalog from :func:`load_index`.
        dates: A list/Series/DatetimeIndex of dates, or a path to a CSV
            containing a date column. A bare date string is read as a CSV path,
            so pass single dates as a one-element list.
        tolerance: Largest accepted gap between a request and its match.
        direction: "nearest", "forward", or "backward".
        date_column: Which CSV column holds the dates. Auto-detected if None.

    Returns:
        DataFrame with columns ``requested``, ``timestep``, ``path`` and
        ``offset_minutes`` (how far the match sits from the request; negative
        means the matched frame is earlier), sorted by timestep.

    Raises:
        ValueError: If no requested date matches any catalog entry.
    """
    requested = _coerce_dates(dates, date_column)
    left = pd.DataFrame({"requested": requested}).sort_values("requested")
    right = index.reset_index()[["timestep", "path"]].sort_values("timestep")

    joined = pd.merge_asof(
        left,
        right,
        left_on="requested",
        right_on="timestep",
        direction=direction,
        tolerance=pd.Timedelta(tolerance),
    )
    matched = joined[joined["path"].notna()].copy()
    if matched.empty:
        raise ValueError(
            f"None of the {len(requested)} requested dates fall within {tolerance} "
            f"of a Surya timestep. The catalog spans {index.index.min()} to "
            f"{index.index.max()} on a 12-minute cadence."
        )
    # Minutes rather than a Timedelta: pandas renders a negative Timedelta as
    # "-1 days +23:58:00", which reads badly for what is really -2 minutes.
    delta = matched["timestep"] - matched["requested"]
    matched["offset_minutes"] = delta.dt.total_seconds() / 60
    return matched.sort_values("timestep").reset_index(drop=True)
