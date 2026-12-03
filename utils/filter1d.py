#!/usr/bin/env python
"""
List of functions for filtering one dimensional data.
"""

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"




import tempfile

import numba as nb
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numba import jit
from scipy import signal

from utils.Utils import parse_memlimit



class SSA:
    """Singular spectrum analysis (SSA) trajectory embedding and reconstruction."""

    __supported_types = (pd.Series, np.ndarray, list)

    def __init__(self, tseries, L="auto", save_mem=True):
        """
        Decomposes the given time series with a singular-spectrum analysis. Assumes
        the values of the time series are recorded at equal intervals.
        Note: Even if an NumPy array or list is used for the initial time series,
        all time series returned will be in the form of a Pandas Series or
        DataFrame object.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        tseries: pd.Series, ndarry or list
            The original time series

        L: int
            The window length. Must be an integer 2 <= L <= N/2, where N is the
            length of the time series.

        save_mem: boolean, default = True
            Conserve memory by not retaining the elementary matrices. Recommended
            for long time series with thousands of values. Defaults to True.

        """
        if L == "auto":
            L = int(0.1 * len(tseries))

        # Tedious type-checking for the initial time series
        if not isinstance(tseries, self.__supported_types):
            raise TypeError(
                "Unsupported time series object. Try Pandas Series, NumPy array or list."
            )

        # Checks to save us from ourselves
        self.N = len(tseries)
        if not 2 <= L <= self.N / 2:
            raise ValueError("The window length must be in the interval [2, N/2].")

        self.L = L
        self.orig_TS = pd.Series(tseries)
        self.K = self.N - self.L + 1

        # Embed the time series in a trajectory matrix
        self.X = np.array([self.orig_TS.values[i : L + i] for i in range(0, self.K)]).T

        # Decompose the trajectory matrix
        self.U, self.Sigma, VT = np.linalg.svd(self.X)
        self.d = np.linalg.matrix_rank(self.X)

        self.TS_comps = np.zeros((self.N, self.d))

        if not save_mem:
            # Construct and save all the elementary matrices
            self.X_elem = np.array(
                [
                    self.Sigma[i] * np.outer(self.U[:, i], VT[i, :])
                    for i in range(self.d)
                ]
            )

            # Diagonally average the elementary matrices, store them as columns in array.
            for i in range(self.d):
                X_rev = self.X_elem[i, ::-1]
                self.TS_comps[:, i] = [
                    X_rev.diagonal(j).mean()
                    for j in range(-X_rev.shape[0] + 1, X_rev.shape[1])
                ]

            self.V = VT.T
        else:
            # Reconstruct the elementary matrices without storing them
            for i in range(self.d):
                X_elem = self.Sigma[i] * np.outer(self.U[:, i], VT[i, :])
                X_rev = X_elem[::-1]
                self.TS_comps[:, i] = [
                    X_rev.diagonal(j).mean()
                    for j in range(-X_rev.shape[0] + 1, X_rev.shape[1])
                ]

            self.X_elem = (
                "Re-run with save_mem=False to retain the elementary matrices."
            )

            # The V array may also be very large under these circumstances, so we won't keep it.
            self.V = "Re-run with save_mem=False to retain the V matrix."

        # Calculate the w-correlation matrix.
        self.calc_wcorr()

    def components_to_df(self, n=0):
        """
        Returns all the time series components in a single Pandas DataFrame object.
        ---------------------------------------------------------------------------

        Parameters
        ----------

        n: int, default = 0
            numbers of components to return. if n==0, all components will be returned
        """
        if n > 0:
            n = min(n, self.d)
        else:
            n = self.d

        # Create list of columns - call them F0, F1, F2, ...
        cols = [f"F{i}" for i in range(n)]
        return pd.DataFrame(
            self.TS_comps[:, :n], columns=cols, index=self.orig_TS.index
        )

    def reconstruct(self, indices):
        """
        Reconstructs the time series from its elementary components, using the given indices. Returns a Pandas Series
        object with the reconstructed time series.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        indices: An integer, list of integers or slice(n,m) object, representing the elementary components to sum.
        """
        if isinstance(indices, int):
            indices = [indices]

        ts_vals = self.TS_comps[:, indices].sum(axis=1)
        return pd.Series(ts_vals, index=self.orig_TS.index)

    @jit(nopython=True)
    def calc_weights(L, K):
        return np.array(
            list(np.arange(L) + 1) + [L] * (K - L - 1) + list(np.arange(L) + 1)[::-1]
        )

    jit_calc_weights = staticmethod(calc_weights)

    def calc_wcorr(self):
        """
        Calculates the w-correlation matrix for the time series.
        ---------------------------------------------------------------------------
        """

        # Calculate the weights
        # w = np.array(list(np.arange(self.L)+1) + [self.L]*(self.K-self.L-1) + list(np.arange(self.L)+1)[::-1])
        w = SSA.jit_calc_weights(self.L, self.K)

        def w_inner(F_i, F_j):
            return w.dot(F_i * F_j)

        # Calculated weighted norms, ||F_i||_w, then invert.
        F_wnorms = np.array(
            [w_inner(self.TS_comps[:, i], self.TS_comps[:, i]) for i in range(self.d)]
        )
        F_wnorms = F_wnorms**-0.5

        # Calculate Wcorr.
        self.Wcorr = np.identity(self.d)
        for i in range(self.d):
            for j in range(i + 1, self.d):
                self.Wcorr[i, j] = abs(
                    w_inner(self.TS_comps[:, i], self.TS_comps[:, j])
                    * F_wnorms[i]
                    * F_wnorms[j]
                )
                self.Wcorr[j, i] = self.Wcorr[i, j]

    def plot_corr(corr, size=8):
        """
        Plots a graphical correlation matrix for a pandas DataFrame.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        corr: ndarray
            correlation matrix for plotting

        size:
            vertical and horizontal size of the plot in inches
        """

        # Plot the correlation matrix
        fig, ax = plt.subplots(figsize=(size, size))
        cax = ax.matshow(corr, cmap="RdYlGn")
        plt.xticks(np.arange(0, len(corr[0])), rotation=90)
        plt.yticks(np.arange(0, len(corr[0])))

        # Add the colorbar legend
        cbar = fig.colorbar(cax, ticks=[-1, 0, 1], aspect=40, shrink=0.8)

    def plot_wcorr(self):
        """
        Plots the w-correlation matrix for the decomposed time series.
        ---------------------------------------------------------------------------
        """

        if self.Wcorr is None:
            self.calc_wcorr()

        SSA.plot_corr(self.Wcorr)


@jit(nopython=True)
def pad_array_mean(x, window, _type="global"):
    """
    Pad array with its mean value with half a window on the left and half a
    window on the right
    ---------------------------------------------------------------------------

    Parameters
    ----------
    x: list of float
        input data
    window: int
        number of values to add to the array in total.

    """
    len_x = x.size
    if _type == "global":
        mean = np.mean(x)
    else:
        mean = (x[:window].mean() + x[-window:].mean()) / 2

    y = np.full(window + len_x, mean)
    y[window // 2 : (-window) // 2] = x
    return y


@jit(nopython=True, cache=True)
def running_mean(x: nb.float32[:], window: nb.int32, _type="global"):
    """
    implementation to calculate the running mean value for a given time series
    and a given window size
    ---------------------------------------------------------------------------

    Parameters
    ----------
    x: list of float
        time series of intensity values
    window: int
        length of window to average
    """

    cumsum = np.cumsum(pad_array_mean(x, window))
    result = (cumsum[window:] - cumsum[:-window]) / float(window)
    return result


@jit(nopython=True)
def cusum(current, window=10, _type="global"):
    """
    Downsample the signal after applying an anti-aliasing filter.
    From Scipy.signal.decimate:
        By default, an order 8 Chebyshev type I filter is used. A 30 point FIR
        filter with Hamming window is used if ftype is ‘fir’.
    ---------------------------------------------------------------------------

    Parameters
    ----------
    current: ndarray
        1D array containing current values in Ampere

    sampleRate: float
        rate of recorded samples in Hz

    decimationFactor: int
        The downsampling factor. When using IIR downsampling, it is recommended
        to call decimate multiple times for downsampling factors higher than 13.

    """
    return running_mean(np.asarray(current), window, _type)


@jit(nopython=True)
def quick_derivative_1d(x, y, window, degree=1):
    """
    ONLY FOR EQUALLY SPACED DATA!!!

            N * sum(x*y) - sum(x) * sum(y)
    slope = ------------------------------
               N * sum(x²) - (sum(x))²

    N... window
    on equally spaced data, sum(x), sum(x²) can be calculated once
    ---------------------------------------------------------------------------

    Parameters
    ----------
    x: list of float
        x-ordinate of input data
    y: list of float
        y-coordinate of input data
    window: int
        number of signals to include to determine the slope at a given position
    degree: int
        degree of derivatisation (N)

    Returns
    -------
    der_x: list of float
        x-ordinates of derivatized data. Length of this will be shorter tha
        input data by the width of the regression window!
    der_y: list of float
        slopes of linear regression (derivative of the input series)"""

    while degree > 1:
        degree -= 1
        _x, _y = quick_derivative_1d(x, y, window)

    der_x = np.linspace(x[:window].mean(), x[-window:].mean(), len(x) - window + 1)

    x = x - np.mean(x)
    _x = x[:window]
    _sum_x = _x.sum()
    _denominator = window * np.square(_x).sum() - np.square(_sum_x)

    der_y = []

    for i in range(0, len(y) - window + 1):
        _y = y[i : i + window]
        _x_y = _x * _y
        der_y.append((window * _x_y.sum() - _sum_x * _y.sum()) / _denominator)

    return list(der_x), der_y


def lowpass_setup(sampleRate, f_pass_kHz, f_stop_kHz=None, lp_type="butterworth"):
    """
    Calculate the butterworth filter parameters for a lowpass filter.
    Calculation can be done once for a given sample rate, lowpass frequency
    and stop frequency. This step is otherwise repeated multiple times,
    unnecessarily.
    ---------------------------------------------------------------------------

    Parameters
    ----------
    sampleRate: float
        rate of recorded samples in Hz

    f_pass_kHz: float
        The critical passband frequency in kHz. For a Butterworth filter, this
        is the point at which the gain drops to 1/sqrt(2) that of the passband
        (the “-3 dB point”).

    f_stop_kHz: float
        The critical stopband frequency in kHz.

    Returns
    -------
    lp_order: tuple of butterworth parameters
        If precalculated, then sample rate, and cut-off frequencies are ignored

    """
    if f_stop_kHz is None:
        # stop band frequency
        f_stop_kHz = f_pass_kHz / 4

    f_pass = 1000 * f_pass_kHz
    f_stop = 1000 * f_stop_kHz
    # pass band freq in radian
    wp = f_pass / (sampleRate / 2)
    # stop band freq in radian
    ws = max(wp * 2, f_stop / (sampleRate / 2))

    # estimate required order of butterworth filter
    N, wn = signal.buttord(wp, ws, 1, 20, fs=sampleRate, analog=False)

    if lp_type == "bessel":
        return signal.bessel(N, Wn=f_pass, fs=sampleRate, btype="low", norm="mag")
    else:
        return signal.butter(
            N, Wn=f_pass, fs=sampleRate, btype="lowpass"
        )  # low pass filter setup


def lowpass(
    data,
    sampleRate=None,
    f_pass_kHz=None,
    f_stop_kHz=None,
    lp_order=None,
    lp_type="butterworth",
):
    """
    Applying a butterworth filter to the data.
    butterworth filter with proper factors is determined based on passband
    cutoff-frequency

    ---------------------------------------------------------------------------

    Parameters
    ----------
    data: ndarray
        1D array containing current values in Ampere

    sampleRate: float
        rate of recorded samples in Hz

    f_pass_kHz: float
        The critical passband frequency in kHz. For a Butterworth filter, this
        is the point at which the gain drops to 1/sqrt(2) that of the passband
        (the “-3 dB point”).

    f_stop_kHz: float
        The critical stopband frequency in kHz.

    lp_order: tuple of butterworth parameters
        If precalculated, then sample rate, and cut-off frequencies are ignored
    """

    if lp_order is not None:
        b, a = lp_order
    else:
        # useless to run if passband is higher than sampleRate
        if f_pass_kHz * 1000 >= sampleRate:
            return data
        b, a = lowpass_setup(sampleRate, f_pass_kHz, f_stop_kHz=None, lp_type=lp_type)

    return signal.filtfilt(b, a, data)


def tv1d_denoise(input_arr, lam):
    """Exact 1D total-variation denoising (Condat's direct O(n) algorithm).

    Solves ``min_x 0.5*||x - y||^2 + lam * sum |x_{i+1} - x_i|`` which yields a
    piecewise-constant result: sharp steps are preserved while Gaussian noise on
    the plateaus is removed. Ideal for step-like nanopore current traces.

    Parameters
    ----------
    input_arr : array-like
        1D input signal.
    lam : float
        Regularization weight. Larger values remove more noise but merge small
        steps; typically chosen proportional to the baseline noise sigma.

    Returns
    -------
    numpy.ndarray
        Denoised, piecewise-constant signal of the same length.
    """
    y = np.asarray(input_arr, dtype=np.float64)
    width = y.shape[0]
    x = np.empty(width, dtype=np.float64)
    if width <= 0:
        return x
    if lam <= 0:
        x[:] = y
        return x

    k = 0
    k0 = 0
    umin = lam
    umax = -lam
    vmin = y[0] - lam
    vmax = y[0] + lam
    kplus = 0
    kminus = 0
    twolambda = 2.0 * lam
    minlambda = -lam

    while True:
        while k == width - 1:
            if umin < 0.0:
                x[k0 : kminus + 1] = vmin
                k0 = kminus + 1
                kminus = k = k0
                vmin = y[k]
                umin = lam
                umax = vmin + umin - vmax
            elif umax > 0.0:
                x[k0 : kplus + 1] = vmax
                k0 = kplus + 1
                kplus = k = k0
                vmax = y[k]
                umax = minlambda
                umin = vmax + umax - vmin
            else:
                vmin += umin / (k - k0 + 1)
                x[k0 : k + 1] = vmin
                return x

        umin += y[k + 1] - vmin
        if umin < minlambda:
            x[k0 : kminus + 1] = vmin
            k0 = kminus + 1
            kplus = kminus = k = k0
            vmin = y[k]
            vmax = vmin + twolambda
            umin = lam
            umax = minlambda
        else:
            umax += y[k + 1] - vmax
            if umax > lam:
                x[k0 : kplus + 1] = vmax
                k0 = kplus + 1
                kplus = kminus = k = k0
                vmax = y[k]
                vmin = vmax - twolambda
                umin = lam
                umax = minlambda
            else:
                k += 1
                if umin >= lam:
                    kminus = k
                    vmin += (umin - lam) / (kminus - k0 + 1)
                    umin = lam
                if umax <= minlambda:
                    kplus = k
                    vmax += (umax + lam) / (kplus - k0 + 1)
                    umax = minlambda


def step_fit_trend(input_arr, penalty):
    """Piecewise-constant fit via binary-segmentation change-point detection.

    Greedily splits the signal at the location of the largest sum-of-squared-error
    reduction while that reduction exceeds ``penalty``. Returns the per-segment
    means, i.e. a hard-edged step approximation of the signal.

    Parameters
    ----------
    input_arr : array-like
        1D input signal.
    penalty : float
        Minimum SSE reduction required to accept a change point. Larger values
        produce fewer steps; typically scaled with the baseline noise variance.

    Returns
    -------
    numpy.ndarray
        Piecewise-constant fit of the same length.
    """
    y = np.asarray(input_arr, dtype=np.float64)
    n = y.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if n == 1:
        out[0] = y[0]
        return out

    csum = np.concatenate(([0.0], np.cumsum(y)))
    csum2 = np.concatenate(([0.0], np.cumsum(y * y)))

    def _sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = csum[b] - csum[a]
        return (csum2[b] - csum2[a]) - s * s / m

    def _best_split(a, b):
        ts = np.arange(a + 1, b)
        if ts.size == 0:
            return 0.0, -1
        n_left = ts - a
        s_left = csum[ts] - csum[a]
        sse_left = (csum2[ts] - csum2[a]) - s_left * s_left / n_left
        n_right = b - ts
        s_right = csum[b] - csum[ts]
        sse_right = (csum2[b] - csum2[ts]) - s_right * s_right / n_right
        gains = _sse(a, b) - (sse_left + sse_right)
        idx = int(np.argmax(gains))
        return float(gains[idx]), int(ts[idx])

    changepoints = set()
    stack = [(0, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        gain, t = _best_split(a, b)
        if t != -1 and gain > penalty:
            changepoints.add(t)
            stack.append((a, t))
            stack.append((t, b))

    bounds = [0] + sorted(changepoints) + [n]
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        out[a:b] = (csum[b] - csum[a]) / (b - a)
    return out


def resampleDecimate(
    data,
    sampleRate,
    decimationFactor=0,
    f_pass_kHz=False,
    f_stop_kHz=None,
    lp_type="butterworth",
    n_pad=0,
    chunkSize=10485760,
    chunkOverlap=1024,
    memlimit="100M",
    verbose=False,
):
    """
    Downsample the signal after applying a butterworth filter.
    butterworth filter with proper factors is determined based on passband
    cutoff-frequency.

    Either decimationFactor and/or f_pass_kHz need to be provided. If no
    decimation factor is provided, the data is only lowpass filtered. if no
    passband frequency is provided, it will be calculated from the decimation
    factor! Data will always be lowpass filtered.

    Downsampling is performed by fast block averaging.
    ---------------------------------------------------------------------------

    Parameters
    ----------
    data: ndarray
        1D array containing current values in Ampere

    sampleRate: float
        rate of recorded samples in Hz

    decimationFactor: int, default = 0
        The downsampling factor used for resampling. If not provided, the data
        will only be lowpass filtered!

    f_pass_kHz: float, default = False
        The critical passband frequency in kHz. For a Butterworth filter, this
        is the point at which the gain drops to 1/sqrt(2) that of the passband
        (the “-3 dB point”).

    f_stop_kHz: float, default = None
        The critical stopband frequency in kHz.

    n_pad:
        number of windows (width = decimationFactor) to add to both ends of the
        list to reduce edge effects during resampling

    chunkSize: int, default = 10485760
        length of data chunk to be resampled at once. data chunks should overlap.
        chunksize is also adjusted to be a multiple of the decimation factor to
        avoid artifacts

    chunkOverlap: int, default = 1024
        length of overlap of the chunks for resampling. Longer chunks should lead
        to less abberant behaviour at the chunk-borders.

    memlimit: str or numeric, default = '100M'
        maximum size of resampled array in memory. size is parsed by parse_memlimit
        function

    verbose: boolean, default = False
        flag indicating whether information is printed to the console.
    """

    # if no passpand frequency is provided, calculate it from DF
    if not f_pass_kHz:
        if decimationFactor <= 1:
            raise ValueError(
                "either decimationFactor or f_pass_kHz need to be provided."
            )
        else:
            # pass band frequency
            f_pass_kHz = sampleRate / decimationFactor / 1000

    if f_stop_kHz is None:
        # stop band frequency
        f_stop_kHz = f_pass_kHz / 4

    # all chunks are treated with overlaps. The initial chunk doesn't have any overlap to the left
    # chunk overlap should be a multiple of decimationfactor to avoid weird edge effects or missing
    # datapoints.
    if decimationFactor:
        chunkOverlap = decimationFactor * (chunkOverlap // decimationFactor)

    start_shift = 0
    stop_shift = chunkSize + chunkOverlap
    first_iteration = True

    # temporary file for resampled data
    resampled_size = int(np.ceil(data.size / decimationFactor))

    if resampled_size * 4 > parse_memlimit(memlimit):
        temp_resample = tempfile.NamedTemporaryFile()
        if verbose:
            print(
                f"expected size of resampled data in memory: {resampled_size * 4:,} Byte\nSaving resampled data to temporary file:",
                temp_resample.name,
            )
        resample_memmap = np.memmap(
            temp_resample, dtype="float32", mode="w+", shape=(resampled_size,)
        )
    else:
        resample_memmap = np.empty(resampled_size)

    # array position to push in the resampled data:
    insert_index = 0

    # iterate over all chunks
    chunk_start_ids = [i for i in range(0, len(data), chunkSize)]
    for i, idx in enumerate(chunk_start_ids):
        input_ = data[idx - start_shift : idx + stop_shift]

        if verbose:
            print(
                f"resampling chunk {i + 1} of {len(chunk_start_ids)} chunk(s)", end="\r"
            )

        if n_pad > 0:
            # determine the window for padding:
            # At least 50 datapoints should be used for padding. Otherwise scales with DF
            window = max(50, n_pad * decimationFactor)

            filtered = lowpass(
                pad_array_mean(input_, window),
                sampleRate,
                f_pass_kHz,
                f_stop_kHz,
                lp_type,
            )

            if decimationFactor > 1:
                resampled = running_mean(filtered, decimationFactor)[
                    window // 2 : (-window) // 2 : decimationFactor
                ]
            else:
                resampled = filtered[window // 2 : (-window) // 2]

        else:
            filtered = lowpass(
                input_, sampleRate, f_pass_kHz, f_stop_kHz, None, lp_type
            )
            if decimationFactor > 1:
                resampled = running_mean(filtered, decimationFactor)[::decimationFactor]
            else:
                resampled = filtered
        resampled = resampled[
            start_shift // decimationFactor : (start_shift + chunkSize)
            // decimationFactor
        ]
        count = len(resampled)
        resample_memmap[insert_index : insert_index + count] = resampled
        insert_index += count
        if first_iteration:
            start_shift = chunkOverlap
            first_iteration = False
    if verbose:
        print()
    return resample_memmap


def BesselFilterPSD(f, psd):
    """
    Bessel filter (from CHIMERA VC100 Matlab files) to apply to PSD
    extrapolate with 36*2//470pF = 4.7MHz
    ---------------------------------------------------------------------------

    Parameters:
    -----------
    f: numpy array
        frequencies

    psd: numpy array
        power spectrum density of recorded data

    Returns:
    --------
    Bessel filtered data
    """
    fc = 1e6
    w = f / fc * np.pi
    Hbessel4 = 105 / np.sqrt(w**8 + 10 * w**6 + 135 * w**4 + 1575 * w**2 + 11025)
    antialiasfilter = Hbessel4 / (1 + (f / 4.7e6) ** 2)
    return psd / (antialiasfilter**2)
