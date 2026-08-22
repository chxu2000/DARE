"""
Utility functions module

Provides common utility functions such as time parsing and file size conversion.
"""
import re
from datetime import datetime
import math


def _phi(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x: float) -> float:
    """Standard normal CDF using erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def var_max_normal(mu: float, sigma: float, c: float) -> float:
    """
    Var(max(X, c)) for X ~ N(mu, sigma^2), computed analytically.
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if sigma == 0.0:
        # Degenerate normal: X is constant mu -> max(mu, c) is constant
        return 0.0

    a = (c - mu) / sigma
    Phi_a = _Phi(a)
    phi_a = _phi(a)
    q = 1.0 - Phi_a  # P(X > c)

    EY = c * Phi_a + mu * q + sigma * phi_a

    EY2 = (c * c) * Phi_a \
          + (mu * mu) * q \
          + 2.0 * mu * sigma * phi_a \
          + (sigma * sigma) * (q + a * phi_a)

    var = EY2 - EY * EY
    # Clamp to 0 for tiny negative values caused by numerical errors
    return max(0.0, var)


def calculate_execution_time(start_time_str: str, end_time_str: str) -> float:
    """
    Calculate execution time in seconds.

    Args:
        start_time_str: Start time in ISO8601 format
        end_time_str: End time in ISO8601 format

    Returns:
        Execution time in seconds
    """
    start_time = parse_iso8601_time(start_time_str)
    end_time = parse_iso8601_time(end_time_str)

    execution_time = (end_time - start_time).total_seconds()

    if execution_time < 0:
        raise ValueError(f"End time {end_time_str} is before start time {start_time_str}")

    return execution_time


def parse_iso8601_time(time_str: str) -> datetime:
    """
    Parse an ISO8601-formatted time string.

    Args:
        time_str: ISO8601 time string

    Returns:
        datetime object
    """
    # Support multiple ISO8601 formats
    formats = [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%fZ",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(time_str, fmt)
        except ValueError:
            continue

    raise ValueError(f"Cannot parse time string: {time_str}")


def parse_file_size(size_str: str, unit: str = 'GiB') -> float:
    """
    Convert a file size string to a float in the specified unit.

    Args:
        size_str: File size string, e.g. "4.2 GiB", "5.9 MiB", "1.2 KiB"
        unit: Target unit, either 'GiB' or 'MiB' (default: 'GiB')

    Returns:
        Float value in the specified unit

    Raises:
        ValueError: Cannot parse file size string or unsupported target unit
    """
    size_str = size_str.strip()

    # Extract numeric value and unit using regex
    match = re.match(r'(\d+\.?\d*)\s*([KMGT]?i?B)', size_str, re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse file size string: {size_str}")

    value = float(match.group(1))
    source_unit = match.group(2).upper()

    # Convert to bytes first
    to_bytes_factors = {
        'B': 1.0,
        'KB': 1000.0,
        'KIB': 1024.0,
        'MB': 1000.0 ** 2,
        'MIB': 1024.0 ** 2,
        'GB': 1000.0 ** 3,
        'GIB': 1024.0 ** 3,
        'TB': 1000.0 ** 4,
        'TIB': 1024.0 ** 4,
    }

    bytes_value = value * to_bytes_factors.get(source_unit, 0.0)

    # Convert from bytes to target unit
    if unit == 'GiB':
        return bytes_value / (1024.0 ** 3)
    elif unit == 'MiB':
        return bytes_value / (1024.0 ** 2)
    else:
        raise ValueError(f"Unsupported target unit: {unit}, only 'GiB' and 'MiB' are supported")
