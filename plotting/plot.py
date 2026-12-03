#!/usr/bin/env python
"""
Functions for creating Nanopore data related plots
"""

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"




import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit



def downsample_minmax_time(y, total_time):
    """Same samples as ``downsample_minmax_per_pixel`` on a full ``linspace`` time axis.

    Builds only the plotted x coordinates, not a time value per raw sample.
    """
    y = np.asarray(y)
    n = int(y.size)
    total_time = float(total_time)
    if n == 0:
        return np.asarray([]), np.asarray([])

    step = max(n // 500, 1)
    trimmed = (n // step) * step
    y_blocks = np.asarray(y[:trimmed]).reshape(-1, step)
    y_plot = np.column_stack((y_blocks.min(axis=1), y_blocks.max(axis=1))).ravel()

    if n == 1:
        x_down = np.array([0.0], dtype=np.float64)
    else:
        # Match ``np.linspace(0, total_time, n)[::step]`` for every kept index.
        # Those indices are never the forced endpoint unless step is 1.
        x_down = np.arange(trimmed // step, dtype=np.float64) * step
        x_down *= total_time / (n - 1)
        if step == 1:
            x_down = np.linspace(0.0, total_time, n, dtype=np.float64)
    return np.repeat(x_down, 2), y_plot


def downsample_minmax_per_pixel(x, y, pixel_width):
    """
    Downsample ``(x, y)`` by keeping per-bin min/max pairs for a quick envelope plot.

    Parameters
    ----------
    x, y : ndarray
        Same-length 1D arrays; ``y`` is reshaped in blocks of ``step`` samples.
    pixel_width : int
        Reserved for future adaptive stepping; currently ``step`` uses ``N // 500``.

    Returns
    -------
    x_plot, y_plot : ndarray
        ``x`` repeated for min/max pairs and interleaved min/max ``y`` values.
    """
    N = len(y)
    step = max(N // 500, 1)  # TODO decide on pixelwidth

    trimmed_length = (N // step) * step
    x_trimmed = x[:trimmed_length]
    y_trimmed = y[:trimmed_length]

    x_reshaped = x_trimmed.reshape(-1, step)
    y_reshaped = y_trimmed.reshape(-1, step)

    x_down = x_reshaped[:, 0]  # or x.mean(axis=1) for smoothing
    y_min = y_reshaped.min(axis=1)
    y_max = y_reshaped.max(axis=1)

    return np.repeat(x_down, 2), np.column_stack((y_min, y_max)).ravel()


def downsample_minmax_per_pixel_v3(x, y, pixel_width):
    """
    Lightweight min/max downsampling variant returning interleaved extrema only.

    Parameters
    ----------
    x, y : ndarray
        Equal-length samples.
    pixel_width : int
        Placeholder for future resolution-aware binning.

    Returns
    -------
    x_downsampled, y_downsampled : ndarray
        ``x`` downsampled on stride ``step`` (repeated) and stacked min/max ``y``.
    """
    N = len(y)
    step = max(N // 500, 1)
    trimmed_length = (N // step) * step

    y_reshaped = y[:trimmed_length].reshape(-1, step)

    y_downsampled = np.stack(
        (y_reshaped.min(axis=1), y_reshaped.max(axis=1)), axis=1
    ).ravel()
    x_downsampled = np.repeat(x[:trimmed_length:step], 2)

    return x_downsampled, y_downsampled


def plot_raw_data(ax, canvas, pp, files, pixel_width=1000, legend_loc="upper right"):
    """
    Draw the concatenated raw trace with per-file separators on ``ax``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (typically cleared by caller).
    canvas : matplotlib.backend_bases.FigureCanvasBase
        Canvas used to call ``draw`` after updating artists.
    pp : Pyporedata
        Source object with ``data``, ``file_lengths``, and ``unit``.
    files : list of str
        Filenames used only for vertical tick labels after each segment.
    pixel_width : int
        Passed to ``downsample_minmax_per_pixel`` for decimation aggressiveness.
    legend_loc : str
        Matplotlib legend location string.
    """
    ax.clear()

    x = np.linspace(0, sum(pp.file_lengths), len(pp.data))
    y = pp.data

    # Min-max downsampling to approximate screen resolution
    x_ds, y_ds = downsample_minmax_per_pixel(x, y, pixel_width)

    ax.plot(x_ds, y_ds, label="Raw (Min/Max)", color="lightsteelblue", linewidth=0.5)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel(f"Current [{pp.unit}]")
    ax.legend(loc=legend_loc)

    # Dynamic y-axis limits
    _range = np.ptp(y)
    ax.set_ylim(np.min(y) - 0.1 * _range, np.max(y) + 0.1 * _range)

    # Vertical separators between files
    vlines = np.cumsum(pp.file_lengths)
    for i, xpos in enumerate(vlines):
        ax.axvline(x=xpos, color="lightcoral", linewidth=0.5)

        if i < len(files):
            label = files[i].split("_")[-1].replace(".log", "")
            ax.text(xpos + 0.5, np.min(y), label, rotation=90, fontsize=8)

    canvas.draw()


def plot_resampled_data(ax, canvas, pp, legend_loc="upper right"):
    """
    Overlay ``pp.resampled`` on an axis that may already contain a raw trace.

    Parameters
    ----------
    ax, canvas : matplotlib objects
        Same contract as ``plot_raw_data``.
    pp : Pyporedata
        Must provide ``resampled`` and ``file_lengths``.
    legend_loc : str
        Legend placement for the resampled line.
    """
    # Remove previous resampled line only (keep raw trace)
    for line in ax.get_lines():
        if line.get_label() == "Resampled":
            line.remove()

    # Resampled trace
    x_r = np.linspace(0, sum(pp.file_lengths), len(pp.resampled))
    y_r = pp.resampled

    # Plot and keep reference to the new resampled line
    (resampled_line,) = ax.plot(
        x_r, y_r, label="Resampled", color="royalblue", linewidth=0.8
    )

    ax.legend(loc=legend_loc)
    canvas.draw()


# -------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------GUI-----------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------------


def gauss(x, a, mean, sigma):
    """Function representing a gaussian curve for fitting of data
    ---------------------------------------------------------------------------
    """
    return (
        a / (sigma * np.sqrt(2 * np.pi)) * np.exp(-((x - mean) ** 2) / (2 * sigma**2))
    )


def fit_gaussian_histogram(y, bins, p0=None):
    hist, binedges = np.histogram(y, bins=bins)
    bins = np.mean(np.vstack([binedges[0:-1], binedges[1:]]), axis=0)
    hist = hist / max(hist)

    # starting estimate of current mean and standard deviation
    if p0 is None:
        p0 = [1, np.mean(y), np.std(y)]

    # fit gaussian to histogram
    return (
        hist,
        bins,
        *curve_fit(
            gauss, bins, hist, p0=p0, bounds=[(0, -np.inf, 0), (np.inf, np.inf, np.inf)]
        ),
    )


def scatter_hist(
    x,
    y,
    xlabel="X",
    ylabel="Y",
    title="",
    figsize=(8, 8),
    binwidth_x=0.1,
    binwidth_y=0.05,
    color="tab:blue",
    alpha=1,
):
    """Draw a Scatterplot of x-y data and show accompanying histograms of the
    x and y data.

    Parameter bin_count is deprecated:
    Bin width was previously calculated from a fixed number of bins.
    # calculate bin sizes for x and y individually.
    # by default, 25 bins will be calculated
    # binwidth = (max(x)-min(x))/bin_count
    ---------------------------------------------------------------------------

    Parameters
    ----------
    x: list of float
        ordinate data of scatter plot
    y: list of float
        coordinate data of scatter plot
    xlabel: string, default = "X"
        label of x-axis in matplotlib figure
    ylabel: string, default = "Y"
        label of y-axis in matplotlib figure
    title: string, default = ""
        title of matplotlib figure
    figsize: tuple of two floats, default = (8, 8)
        size of figure in inches (width, height)
    binwidth_x: float, default = 0.1
        width of bins used for histogram plots for x-axis
    binwidth_y: float, default = 0.05
        width of bins used for histogram plots for y-axis

    Returns
    -------
    fig:
        figure object for matplotlib graph
    ax:
        main axis object for matplotlib graph


    """
    # start with a square Figure
    fig = plt.figure(figsize=figsize)

    gs = fig.add_gridspec(
        2, 2, width_ratios=(7, 2), height_ratios=(2, 7), wspace=0.05, hspace=0.05
    )

    ax = fig.add_subplot(gs[1, 0])
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax)

    # use the previously defined function
    # no labels
    ax_histx.tick_params(axis="x", labelbottom=False)
    ax_histy.tick_params(axis="y", labelleft=False)

    # the scatter plot:
    ax.scatter(x, y, color=color, alpha=alpha)
    ax.set_xlim(-6, 0)

    bins = np.arange(min(x), max(x) + binwidth_x, binwidth_x)
    # plot x histogram
    ax_histx.hist(x, bins=bins)

    bins = np.arange(min(y), max(y) + binwidth_y, binwidth_y)
    # plot y histogram
    ax_histy.hist(y, bins=bins, orientation="horizontal")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return fig, ax


def plotNoiseAnalysis(pp, figsize=(10, 5), show=True, bessel=True):
    """Plot the power spectral density functio of the dataset"""
    # Analyse power spectrum density and RMS noise

    freq, psd, rms = pp.noiseAnalysis(bessel=True)

    ## Plotting routine
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 10)

    ax1 = plt.subplot(gs[0, :5])
    ax1.plot(freq, psd * 1e6, label="python", c="tab:green")  # nA to pA conversion

    ax1.set_yscale("log")
    ax1.set_xscale("log")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Input-referred power (pA²/Hz)")
    ax1.grid(which="major")
    ax1.grid(color="#DDDDDD", linestyle="--", linewidth=0.5, which="minor")

    ax2 = plt.subplot(gs[0, 5:10])
    ax2.plot(freq, rms * 1e3, c="tab:green")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("input-referred integrated noise current (pA$_{RMS}$)")
    ax2.grid(which="major")
    ax2.grid(color="#DDDDDD", linestyle="--", linewidth=0.5, which="minor")

    plt.tight_layout()
    if show:
        plt.show()

    return fig, ax1, ax2


def quickPlot(pp, figsize=(10, 5), limit=False, show=True):
    start = 0
    stop = pp.resampled.size
    fig_width = figsize[0]
    if not limit:
        limit = fig_width * 300
    df = int(np.ceil(pp.data.size / pp.resampled.size))
    sr = pp.sampleRate / df
    ds = int((stop - start) / limit) + 1

    # number of datapoints to plot
    samples = (stop - start) // ds

    x = np.linspace(start / sr, stop / sr, samples)
    y_arr = np.array_split(pp.resampled[start:stop], samples)
    min_ = [np.min(a) for a in y_arr]
    mean_ = [np.mean(a) for a in y_arr]
    max_ = [np.max(a) for a in y_arr]
    x_ = np.linspace(start / sr, stop / sr, len(min_))

    fig = plt.figure(figsize=(fig_width, 6))
    plt.fill_between(x_, min_, max_)
    plt.plot(x_, min_, c="tab:blue", label="resampled data")
    plt.plot(x_, max_, c="tab:blue")
    plt.plot(x_, mean_, c="tab:red", label="mean")

    plt.legend()

    plt.tight_layout()
    if show:
        plt.show()

    return fig


def plotTimeAnalysis(
    pp,
    figsize=(10, 5),
    decimationFactor=10,
    segment_duration=0.5,
    p0=None,
    verbose=False,
    show=True,
    block=False,
):
    # generate time domain for plotting of actual traces
    df = pd.DataFrame(
        {
            "time": np.linspace(0, len(pp.data) / pp.sampleRate, pp.size),
            "current": pp.data,
        }
    )

    if verbose:
        print("created dataframe")

    # resample, applying antialiasing
    pp.resampleDecimate(decimationFactor=decimationFactor)
    sampled_df = pd.DataFrame(
        {
            "time": np.linspace(0, np.sum(pp.file_lengths), len(pp.resampled)),
            "current": pp.resampled,
        }
    )

    if verbose:
        print("resampled decimated data")

    # resample by taking every xth value (For quick plotting only!!!)
    downsampled_df = df.iloc[:: int(len(pp.data) / 2**16)].copy()

    if verbose:
        print("downsampled dataframe ", int(len(pp.data) / 2**16))

    # fit gaussian to histogram
    hist, bins, popt, pcov = fit_gaussian_histogram(pp.data, bins=2**9, p0=p0)
    if popt[1] > 0:
        invert = 1
    else:
        invert = -1

    # calculating rmsq and peak-to-peak noise

    segment_length = int(pp.sampleRate * segment_duration)

    num_segments = len(pp.data) // segment_length
    segments = np.array_split(pp.data[: num_segments * segment_length], num_segments)

    peak_to_peak_noise = [np.ptp(seg) for seg in segments]
    rms_noise = [np.sqrt(np.mean((seg - np.mean(seg)) ** 2)) for seg in segments]

    avg_peak_to_peak = np.mean(peak_to_peak_noise)
    avg_rms = np.mean(rms_noise)

    print(f"Average peak-to-peak noise: {avg_peak_to_peak:.3f}")
    print(f"Average RMS: {avg_rms:.3f}")

    ## Plotting routine
    # Create figure
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 10)

    # plot time analysis
    ax1 = plt.subplot(gs[0, :7])
    ax1.plot(downsampled_df["time"], invert * downsampled_df["current"])
    ax1.plot(sampled_df["time"], invert * sampled_df["current"], c="tab:orange")
    ax1.set_ylabel("Current[" + pp.unit + "]")
    ax1.set_xlabel("Time[s]")

    plt.figtext(
        0.61,
        0.9,
        f"I_PtP: {avg_peak_to_peak:.2f} nA\nI_rms: {(avg_rms * 1000):.0f} pA",
        horizontalalignment="center",
        verticalalignment="center",
        wrap=True,
        bbox={"facecolor": "gray", "alpha": 0.3, "pad": 5},
        fontsize=10,
        color="k",
    )

    if verbose:
        print(f"Gauss-fit (original)  µ:{popt[1]:.3f} nA σ:{popt[2]:.4f} nA")

    # create secondary plot for current distribution plots
    ax2 = plt.subplot(gs[0, 7:10], sharey=ax1)

    # plot gaussian of RAW current distribution
    x = np.linspace(min(df["current"]), max(df["current"]), num=100)
    ax2.plot(gauss(x, *popt), invert * x, "r:", label="fit")
    ax2.fill_betweenx(invert * bins, hist, color="tab:blue", label="Raw")

    # fit gaussian to histogram
    hist, bins, popt, pcov = fit_gaussian_histogram(
        sampled_df["current"], bins=2**9, p0=popt
    )

    if verbose:
        print(f"Gauss-fit (resampled)  µ:{popt[1]:.3f} nA σ:{popt[2]:.4f} nA")

    # plot gaussian of resampled current distribution
    x = np.linspace(min(df["current"]), max(df["current"]), num=100)
    ax2.plot(gauss(x, *popt), invert * x, "b:", label="fit")
    ax2.fill_betweenx(invert * bins, hist, color="tab:orange", label="Resampled")

    ax2.set_xlabel("Frequency")
    ax2.legend(loc=1)
    ax2.set_ylim(np.mean(pp.data) - 4, np.mean(pp.data) + 4)
    # ax2.set_xscale('log')
    plt.tight_layout()
    if show:
        plt.show(block=block)
        plt.draw()
        plt.pause(0.1)

    return sampled_df, popt
