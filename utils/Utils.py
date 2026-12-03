__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import os
import re


def parse_memlimit(memlimit):
    """
    Parse user-facing memory limit strings into a byte count (integer).

    Parameters
    ----------
    memlimit : str, int, float, or False
        Examples: ``\"2G\"``, ``\"2000M\"``, raw integer bytes, numeric string.
        ``False`` disables the cap (loader treats as unlimited for this helper).

    Returns
    -------
    int or False
        Limit in bytes, or ``False`` when no limit is requested.

    Notes
    -----
    Suffix multipliers use decimal SI powers (``K``, ``M``, ``G``, ``T``).
    """
    if memlimit:
        if isinstance(memlimit, str):
            try:
                lim_ = int(float(memlimit))
                return lim_
            except ValueError:
                pass
            try:
                res_ = re.split(r"(?=[KMGT])", memlimit.upper())
                i = float(res_[0])
                x = res_[1][0]
                lim_ = int(
                    i
                    * {"K": 1000, "M": 1000000, "G": 1000000000, "T": 1000000000000}[x]
                )
                return lim_
            except (ValueError, IndexError):
                pass
        else:
            return int(memlimit)

    return False


def format_sample_rate(sample_rate_hz):
    """
    Return a human-readable sample rate magnitude with SI unit label.

    Parameters
    ----------
    sample_rate_hz : float
        Rate in hertz.

    Returns
    -------
    value_str : str
        Numeric string with three decimals.
    unit : str
        ``\"Hz\"``, ``\"kHz\"``, or ``\"MHz\"`` depending on magnitude.
    """
    if sample_rate_hz >= 1_000_000:
        return f"{sample_rate_hz / 1_000_000:.3f}", "MHz"
    elif sample_rate_hz >= 1_000:
        return f"{sample_rate_hz / 1_000:.3f}", "kHz"
    else:
        return f"{sample_rate_hz:.3f}", "Hz"


if __name__ == "__main__":
    print(parse_memlimit("2G"))
    print(parse_memlimit("2000M"))
    print(parse_memlimit("2e6K"))
    print(parse_memlimit("2e9"))
    print(parse_memlimit("2.6G"))
    print(parse_memlimit(2e9))
    print(parse_memlimit(1))
    print(parse_memlimit(0))
    print(parse_memlimit(False))
