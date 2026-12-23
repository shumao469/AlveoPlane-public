from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


_TRUE_STRINGS = {"1", "true", "yes", "y", "t"}
_FALSE_STRINGS = {"0", "false", "no", "n", "f", ""}


def scalar_is_missing(value: Any) -> bool:
    """Return True for scalar missing values without evaluating pd.NA as bool."""
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except Exception:
        return False
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    # This helper is intentionally for scalars. Arrays/Series are not treated
    # as a single missing value.
    return False


def flag_is_one(value: Any, default: bool = False) -> bool:
    """Safely interpret nullable CSV/Pandas values as a binary flag.

    pd.NA cannot be used in ``if value`` or ``value or 0`` because its truth
    value is ambiguous. This function handles pd.NA, NaN, numeric values, and
    common text encodings deterministically.
    """
    if scalar_is_missing(value):
        return bool(default)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    try:
        return float(value) == 1.0
    except (TypeError, ValueError, OverflowError):
        return bool(default)


def finite_float(value: Any, default: float = float("nan")) -> float:
    """Convert a nullable scalar to finite float, otherwise return default."""
    if scalar_is_missing(value):
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if np.isfinite(number) else float(default)
