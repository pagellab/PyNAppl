#!/usr/bin/env python
"""Event class holding all required information on events"""

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"




import pickle
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.integrate import simpson
from scipy.optimize import curve_fit

from utils.filter1d import SSA, cusum
from plotting.plot import gauss, scatter_hist



@dataclass
class Event:
    r"""Nanopore events to translocations of a molecule through the pore which
    is accompanied by a drop in observable current during the short
    translocation period


         start           end
    _______|              |______  _ _
           \              /         |
            \            /          | blockage_depth
             \__________/          _|_
          |               |
    noise |     event     | noise
    ---------------------------------------------------------------------------

    Parameters
    ----------
    start_time: float
        time in seconds of the start of an event. This corresponds to the
        time of falling flank, determined by a minimum in slope

    end_time: float
        time in seconds of the end of an event. This corresponds to the
        time of rising flank, determined by a maximum in slope

    duration: float
        length of an event in milliseconds

    avg_noise: float
        noise-level in nA before and after the event (baseline)

    blockage_depth: float
        difference in current of blocked and average noise current of the free
        pore

    x: numpy ndarray of float
        ordinate (time) axis of the event including >= 10% noise before and after the event.
        time points are equally spaced based on samplerate. Time is usually in ms

    y: numpy ndarray of float
        coordinate (current) axis of the event in nA.

    """

    start_time: float
    end_time: float
    avg_noise: float
    avg_blockage_current: float

    # Derive duration, blockage metrics, and SSA placeholders from stored fields.
    def __post_init__(self):
        self.duration = self.end_time - self.start_time
        self.blockage_depth = self.avg_noise - self.avg_blockage_current
        self.blockage_ratio = self.blockage_depth / self.avg_noise
        self.normalized = False
        self._max = 1
        self._min = 0
        self.cusum = None
        self.ssa_trend = None
        self.ssa_periodic = None
        self.ssa_noise = None

    def set_XY(self, time, current):
        """
        Function to add actual event data to the event
        ---------------------------------------------------------------------------

        Parameters
        ----------
        x: list of float
            ordinate (time) axis of the event including >= 10% noise before and after the event.
            time points are equally spaced based on samplerate. Time is usually in ms

        y: list of float
            coordinate (current) axis of the event in nA.

        """
        self.x = np.asarray(time)
        self.y = np.asarray(current)

    def get_cusum(self, window=4):
        """
        calculate the rolling average with a defined window size. stores the
        cumulative sum as an np.ndarray in self.cusum. data will be padded
        left and right with the average value. The algorithm will therefore
        introduce artifacts at the border of the array.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        window: int, Default = 4
            number of values to average for the cusum algorithm

        Returns
        -------
        returns np.ndarray with cusum values

        """
        self.cusum = np.asarray(cusum(self.y, window=window))
        return self.cusum

    def get_SSA(self):
        """calculate the components of the singular spectrum analysis
        (see https://en.wikipedia.org/wiki/Singular_spectrum_analysis)
        ---------------------------------------------------------------------------

        Parameters
        ----------
        y: np.ndarray or list
            list of intensities

        Returns
        -------
        pd.DataFrame
            trend, periodic and noise component of the singular spectrum analysis

        """
        if self.ssa_trend is None:
            F_ssa = SSA(self.y)
            ssa_components_df = F_ssa.components_to_df()
            noise_start = int(ssa_components_df.shape[1] / 2)
            if F_ssa.Wcorr[0, 1] > 0.1:
                trend_end = 2
            else:
                trend_end = 1

            self.ssa_trend = ssa_components_df.iloc[:, :trend_end].sum(axis=1)
            self.ssa_periodic = ssa_components_df.iloc[:, trend_end:noise_start].sum(
                axis=1
            )
            self.ssa_noise = ssa_components_df.iloc[:, noise_start:].sum(axis=1)

        return pd.DataFrame(
            {
                "trend": self.ssa_trend,
                "periodic": self.ssa_periodic,
                "noise": self.ssa_noise,
            }
        )

    def interpolate(self, length, inplace=False):
        """
        up or downsample the event to match the number of datapoints to the given
        length parameter. Interpolation is based on simple linear interpolation.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        length: int
            length of resulting list after resampling

        inplace: boolean, default = True
            if True, this will interpolate the original data and overwrite the
            original time series
        """
        if length != len(self.y):
            f = interpolate.interp1d(self.x, self.y)
            x = np.linspace(min(self.x), max(self.x), length)
            y = f(x)
        else:
            x = self.x
            y = self.y

        if inplace:
            self.x = np.asarray(x)
            self.y = np.asarray(y)
        else:
            e = self.copy()
            e.set_XY(x, y)
            # e.get_SSA()
            return e

    def normalize(self, _min=0, _max=1, inplace=False):
        """
        min-max scaler for event normalization
        ---------------------------------------------------------------------------

        Parameters
        ----------
        _min: float, Default = 0
            minimum expected value

        _max: float, Default = 1
            maximum expected value (average noise level before and after the event

        inplace: boolean, default = True
            if True, this will interpolate the original data and overwrite the
            original time series

        Returns
        -------
        depending on inplace, it will return a new object with the normalized
        values or None

        """
        if self.normalized:
            y = self.y
        else:
            y = (self.y - _min) / (_max - _min)
            self.normalized = True
            self._min = _min
            self._max = _max

        if inplace:
            self.y = np.asarray(y)
            self.get_SSA()
        else:
            e = self.copy()
            e.set_XY(self.x, y)
            e.get_SSA()
            return e

    def unnormalize(self, inplace=False):
        """
        invert previous normalization to yield original values
        ---------------------------------------------------------------------------

        Parameters
        ----------
        inplace: boolean, default = True
            if True, this will interpolate the original data and overwrite the
            original time series

        Returns
        -------
        depending on inplace, it will return a new object with the unnormalized
        values or None
        """

        if self.normalized:
            y = self.y * (self._max - self._min) + self._min
        else:
            y = self.y

        if inplace:
            self.y = np.asarray(y)
            self.normalized = False
        else:
            e = self.copy()
            e.set_XY(self.x, y)
            e.get_SSA()
            return e

    # Export event scalars and arrays into a plain dict (e.g. for debugging or IO).
    def as_dict(self):
        return {
            "start_time": self.start_time,
            "end_time": self.end_time,
            "avg_noise": self.avg_noise,
            "blockage_depth": self.blockage_depth,
            "time": self.x,
            "current": self.y,
            "cusum": self.cusum,
            "ssa_trend": self.ssa_trend,
            "ssa_periodic": self.ssa_periodic,
            "ssa_noise": self.ssa_noise,
        }

    # Clone the event with the same time/current trace and derived blockage fields.
    def copy(self):
        event = Event(
            self.start_time,
            self.end_time,
            self.avg_noise,
            self.avg_noise - self.blockage_depth,
        )
        event.set_XY(self.x, self.y)
        return event

    # Short human-readable summary for logging or debugging.
    def __str__(self):
        return f"{self.start_time:.2f}-{self.end_time:.2f} noise:{self.avg_noise:.2f} blockage_depth:{self.blockage_depth:.2f} blockage_ratio:{100 * self.blockage_ratio:.1f}%"


def select_scatter_samples(
    event,
    *,
    threshold_percent=0.05,
    max_points_per_event=10,
    ignore_edge_points=32,
    ddy_thresh=0.0,
):
    """Return global times and currents for samples used in the scatter plot.

    Uses the same plateau-selection rules as ``EventContainer.get_scatter_data``.
    """
    if not hasattr(event, "ssa_event_x") or not hasattr(event, "ssa_event_y"):
        return np.array([]), np.array([])

    ssa_x = np.asarray(event.ssa_event_x, dtype=float)
    ssa_y = np.asarray(event.ssa_event_y, dtype=float)
    if ssa_x.size < 2 or ssa_y.size < 2:
        return np.array([]), np.array([])

    f = interpolate.interp1d(ssa_x, ssa_y, kind="cubic", assume_sorted=True)
    x_interp = np.linspace(ssa_x.min(), ssa_x.max(), 256)
    y_interp = f(x_interp)

    start = ignore_edge_points
    end = len(x_interp) - ignore_edge_points

    if end - start <= 3:
        idx_use = np.array([np.argmin(y_interp)])
    else:
        y_sel = y_interp[start:end]

        dy = np.gradient(y_sel)
        dy_abs = np.abs(dy)
        ddy = np.gradient(dy)

        threshold = threshold_percent * np.max(dy_abs)

        flat_local = np.where(dy_abs <= threshold)[0]

        if flat_local.size == 0:
            flat_local = np.array([np.argmin(y_sel)])

        depth = event.avg_noise - y_sel
        if np.any(depth > 0):
            depth_norm = depth / np.max(depth)
            deep_mask = depth_norm >= 0.6
            flat_local = flat_local[deep_mask[flat_local]]

        if flat_local.size == 0:
            flat_local = np.array([np.argmin(y_sel)])

        keep = []
        for i in flat_local:
            if ddy[i] >= ddy_thresh:
                keep.append(i + start)

        kept_global = np.array(keep, dtype=int)

        local_min = np.argmin(y_sel) + start
        if local_min not in kept_global:
            kept_global = np.append(kept_global, local_min)

        kept_global = np.unique(kept_global)

        if len(kept_global) > max_points_per_event:
            kept_global = kept_global[np.argsort(y_interp[kept_global])]
            kept_global = kept_global[:max_points_per_event]

        idx_use = np.sort(kept_global)

    return x_interp[idx_use], y_interp[idx_use]


class EventContainer:  # TODO: always save raw data in Eventcontainer
    """
    Container class for multiple events from a single experiment.
    ---------------------------------------------------------------------------

    Parameters
    ----------

    events: list of pyporenano.main.Events
        list of all identified Events of a single experiment

    file_list: list of str
        list of all file names used for the identification of the events

        total_time: float
        total time of the experiment in seconds (~2.5165824 times the number of files)
    """

    # Hold ordered events plus originating filenames and total measurement duration.
    def __init__(self, events=[], file_list=[], total_time=0):
        self.events = events
        self.file_list = file_list
        self.total_time = (
            total_time  # 2.5165824 * len(file_list) # estimate of measurement time
        )
        self.shape = len(events)

    @classmethod
    def from_file(cls, file: str):
        """
        Loads an EventContainer from a pickle saved file
        ---------------------------------------------------------------------------

        Parameters
        ----------
        file: str
            path to pickle-file

        Returns
        -------
        new EventContainer object
        """

        obj = EventContainer()
        with open(file, "rb") as inp:
            obj = pickle.load(inp)
        return obj

    def add_event(self, event):
        """
        adds an event or a list of events to the existing list of events.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        event: event or list of event
            event(s) to add to the EventContainer
        """
        if isinstance(event, Iterable):
            self.events.extend(list(event))
        else:
            self.events.append(event)

    def add_file(self, file):
        """
        adds a file name or list of file names to the existing list of file names
        ---------------------------------------------------------------------------

        Parameters
        ----------
        file: str or list of str
            file(s) to add to the EventContainer

        """
        if isinstance(file, Iterable):
            self.file_list.extend(list(file))
        else:
            self.file_list.append(file)

    def save_to_file(self, file):
        """
        Saves the EventContainer in pickle format.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        file: str
            path to pkl file to store the EventContainer to

        """
        with open(file, "wb") as outp:
            pickle.dump(self, outp, pickle.HIGHEST_PROTOCOL)

    def as_DataFrame(self):
        """
        Converts the EventContainer to a pandas.DataFrame. Does not retain any
        X/Y-data. Only properties of the events are stored. indices provided in
        the DataFrame correspond to the indices of the Event in the EventContainer.
        ---------------------------------------------------------------------------

        Returns
        -------
        returns pandas.DataFrame with relevant information regarding each event as
        a row in the DataFrame
        """
        return pd.DataFrame(
            data=[
                (
                    i,
                    e.start_time,
                    e.avg_noise,
                    e.blockage_depth,
                    e.blockage_ratio,
                    e.duration,
                )
                for i, e in enumerate(self.events)
            ],
            columns=[
                "index",
                "start_time",
                "baseline_noise",
                "blockage_depth",
                "blockage_ratio",
                "duration",
            ],
        )

    def event_plot_overlay(
        self,
        type_="ssa",
        skip=1,
        max_plots=False,
        random_seed=False,
        verbose=False,
        show=False,
    ):  # TODO
        """
        Plot overlay of events in normalized time domain.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        type_: str ['ssa', 'cusum' 'raw'], default ssa
            type of data handling before plotting. By default singulart spectrum
            analysis is performed. raw shows raw data, cusum shows running mean.

        skip: int, default = 1
            plotting all events can be time-consuming. A skip value of n will only
            use every nth event for plotting, therefore saving time.

        verbose: boolean, default = False
            print information to console during runtime
        """
        if show:
            plt.show(block=False)
        #### TODO variable fig size
        fig_overlay, ax_overlay = plt.subplots(1, 1, figsize=(5, 5), sharey="all")
        alpha = 1 / (10 * np.log10(len(self.events)))

        event_list = self.events[::skip]
        if max_plots and max_plots < len(event_list):
            if random_seed:
                random.seed(random_seed)
            event_list = random.sample(event_list, max_plots)

        for i, event in enumerate(event_list):
            if verbose:
                print(
                    f"Plotting event {i + 1} of {(len(self.events) // skip)}", end="\r"
                )

            start = time.time()
            ev_copy = event.interpolate(128, inplace=False)

            if type_ == "raw":
                ax_overlay.plot(ev_copy.x, ev_copy.y, c="b", alpha=alpha)
                ax_overlay.set_title(
                    f"{i + 1}/{len(self.events)} events ({len(self.events) / self.total_time:.1f} Hz) RAW"
                )
            elif type_ == "cusum":
                ax_overlay.plot(
                    ev_copy.x, ev_copy.get_cusum(window=10), c="g", alpha=alpha
                )
                ax_overlay.set_title(
                    f"{i + 1}/{len(self.events)} events ({len(self.events) / self.total_time:.1f} Hz) CUSUM"
                )
            else:
                ssa_df = ev_copy.get_SSA()
                ax_overlay.plot(
                    ev_copy.x, ev_copy.ssa_trend, c="r", alpha=alpha * 2
                )  # TODO Plot New SSA Events, set event start as y = 0 so all events are on same hight
                ax_overlay.set_title(
                    f"{i + 1}/{len(self.events)} events ({len(self.events) / self.total_time:.1f} Hz) SSA"
                )
            if show:
                if i % 10 == 0:
                    plt.draw()
                    plt.pause(0.001)
        if verbose:
            print()
            print("plotting overlay")
        ax_overlay.set_ylabel("Current [nA]")
        ax_overlay.set_ylim(bottom=-1)
        ax_overlay.vlines(x=[0, 1], ymin=-5, ymax=12, alpha=0.5, colors="r")
        ax_overlay.set_xlabel("Normalized translocation time")
        if show:
            plt.draw()
            plt.pause(0.001)
            plt.show()
        _lim = ax_overlay.get_ylim()

        fig_overlay.tight_layout()
        return fig_overlay, ax_overlay

    def time_plot(self):
        """
        Plots a histogramm of events over analysis time. This indicates problems
        during acquisition.
        ---------------------------------------------------------------------------
        """
        fig_time, ax_time = plt.subplots(1, 1, figsize=(8, 5), sharey="all")
        df = self.as_DataFrame()
        ax_time.hist(x=df["start_time"], bins=max(10, len(self.events) // 20))
        ax_time.set_ylabel("# events")
        ax_time.set_xlabel("Analysis time [s]")
        fig_time.tight_layout()
        return fig_time, ax_time

    def scatter_plot(
        self,
        SSA_Method=True,
        binwidth_x=0.1,
        binwidth_y=0.05,
        xlim=False,
        ylim=False,
        alpha=0.005,
    ):
        """
        Plots annotated scatter plot of all events with blockage vs event duration
        ---------------------------------------------------------------------------
        Parameters
        ----------
        SSA_Method: TODO

        x_lim: tuple of float, default False
            limits for plotting x-axis
        y_lim: tuple of float, default False
            limits for plotting y-axis
        binwidth_x: float, default = 0.1
            width of bins used for histogram plots for x-axis
        binwidth_y: float, default = 0.05
            width of bins used for histogram plots for y-axis"""

        if SSA_Method:
            blockage_copy = []
            duration_copy = []
            SSA_Copys = []

            for i, event in enumerate(self.events):
                f = interpolate.interp1d(event.ssa_event_x, event.ssa_event_y)
                x = np.linspace(min(event.ssa_event_x), max(event.ssa_event_x), 256)
                y = f(x)

                ssa_copy = event
                ssa_copy.set_XY(x, y)

                blockage_copy.append(ssa_copy.y)
                duration_copy.append(np.full(len(ssa_copy.y), event.duration))

                SSA_Copys.append(ssa_copy)

            blockage = event.avg_noise - np.asarray(blockage_copy).flatten()
            duration = np.asarray(duration_copy).flatten()

        else:
            df = self.as_DataFrame()
            blockage = list(df["blockage_depth"])
            duration = df["duration"]

        binwidth_y = binwidth_y
        binwidth_x = binwidth_x
        log_duration = np.log10(np.array(duration))

        fig_scatter, ax_scatter = scatter_hist(
            log_duration,
            blockage,
            binwidth_x=binwidth_x,
            binwidth_y=binwidth_y,
            xlabel="log10(event duration[s])",
            ylabel="blockage depth[nA]",
            alpha=alpha,
        )

        if xlim:
            ax_scatter.set_xlim(left=xlim[0], right=xlim[1])
        else:
            ax_scatter.set_xlim(left=-6, right=0)

        if ylim:
            ax_scatter.set_ylim(bottom=ylim[0], top=ylim[1])
        else:
            min_blockage = min(blockage)
            max_blockage = max(blockage)
            range_blockage = max_blockage - min_blockage
            ax_scatter.set_ylim(
                bottom=min_blockage - 0.1 * range_blockage,
                top=max_blockage + 0.1 * range_blockage,
            )

        return fig_scatter, ax_scatter

    def get_scatter_data(
            self,
            threshold_percent=0.05,
            max_points_per_event=10,
            ignore_edge_points=32,
            ddy_thresh=0.0,
            progress_callback=None,
    ):
        """
        Build scatter data for GUI use.

        Interpolates each event's SSA-shaped trace, then subsamples flat, deep
        regions of the blockage to avoid overcrowding the scatter plot.

        Parameters
        ----------
        threshold_percent : float
            Gradient magnitude below ``threshold_percent * max(|dy|)`` counts as
            ``flat`` on the selected interior window.
        max_points_per_event : int
            Cap on scatter points retained per event after filtering.
        ignore_edge_points : int
            Number of samples dropped at each end of the 256-point SSA resample
            before plateau detection.
        ddy_thresh : float
            Minimum second derivative on a flat index to keep that index as a
            candidate plateau sample.
        progress_callback : callable, optional
            ``progress_callback(done, total)`` during the per-event loop.

        Returns
        -------
        dict
            ``x`` : ndarray, log10(duration in seconds) per point.
            ``y`` : ndarray, blockage depth in nA.
            ``event_indices`` : ndarray of int, source event index per point.
        """

        all_x = []
        all_y = []
        all_event_indices = []

        total_events = max(1, len(self.events))
        progress_step = max(1, total_events // 40)
        for event_index, event in enumerate(self.events):
            sample_times, sample_currents = select_scatter_samples(
                event,
                threshold_percent=threshold_percent,
                max_points_per_event=max_points_per_event,
                ignore_edge_points=ignore_edge_points,
                ddy_thresh=ddy_thresh,
            )
            if sample_times.size > 0:
                blockage = event.avg_noise - sample_currents
                duration = np.full(len(blockage), event.duration)

                all_x.extend(np.log10(duration))
                all_y.extend(blockage)
                all_event_indices.extend([event_index] * len(blockage))

            if (
                progress_callback
                and (
                    event_index == 0
                    or event_index == len(self.events) - 1
                    or (event_index + 1) % progress_step == 0
                )
            ):
                progress_callback(event_index + 1, total_events)

        return {
            "x": np.asarray(all_x),
            "y": np.asarray(all_y),
            "event_indices": np.asarray(all_event_indices, dtype=int),
        }

    def ECD_plot(self, pp, ECD_binwidth_x=5, figsize=(8, 8)):
        """
        Histogram of event charge deficit (ECD) with an overlaid Gaussian fit.

        ECD is integrated ``(baseline - current)`` over each event's time base.

        Parameters
        ----------
        pp : Pyporedata
            Passed for API symmetry; ECD uses per-event ``y`` and time span only.
        ECD_binwidth_x : float
            Histogram bin width in ECD units.
        figsize : tuple of float
            Matplotlib figure size in inches.

        Returns
        -------
        matplotlib.figure.Figure
            Figure handle for the ECD bar plot and fitted curve.
        """
        ECD_list = []

        for i, event in enumerate(self.events):
            ECD_list.append(
                simpson(
                    y=event.avg_noise - event.y,
                    x=np.linspace(event.start_time, event.end_time, len(event.y)),
                    dx=((event.end_time - event.start_time) / len(event.y)),
                )
            )  # TODO: , dx = stop - start / #datanpunkte

        fig_ECD = plt.figure(figsize=figsize)

        ECD_binwidth_x = ECD_binwidth_x
        bins_x = np.arange(
            min(ECD_list), max(ECD_list) + ECD_binwidth_x, ECD_binwidth_x
        )
        hist_ECD, binedges_ECD = np.histogram(ECD_list, bins_x)

        plt.xlabel("ECD")
        plt.ylabel("Frequency")
        plt.title("ECD Plot")

        plt.bar(bins_x[:-1], hist_ECD, edgecolor="k", width=ECD_binwidth_x)

        x = bins_x[:-1] + ECD_binwidth_x / 2  # Center points of bins
        y = hist_ECD

        popt, pcov = curve_fit(
            gauss, x, y, p0=[max(y), np.mean(ECD_list), np.std(ECD_list)]
        )

        peak_x = popt[1]

        plt.xlim(0, 2 * peak_x)
        plt.plot(x, gauss(x, *popt), color="red")
        plt.figtext(
            0.778,
            0.84,
            f"max ECD: {peak_x:.2f} ke",
            horizontalalignment="center",
            verticalalignment="center",
            wrap=True,
            bbox={"facecolor": "gray", "alpha": 0.3, "pad": 5},
            fontsize=10,
            color="k",
        )

        return fig_ECD

    def __getitem__(self, index):
        """
        ---------------------------------------------------------------------------

        Parameters
        ----------
        index: int
            index of event to retrieve

        Returns
        -------
        Event at index in self.events
        """
        return self.events[index]

    def __len__(self):
        """
        returns the number of stored events as the length of the EventContainer
        ---------------------------------------------------------------------------

        Returns
        -------
        lenght: int
        """
        return len(self.events)

    def __iter__(self):
        """
        returns an iterator used for loops. Sets the iteration count to 0
        ---------------------------------------------------------------------------

        """
        self.event_id = 0
        return self

    def __next__(self):
        """
        gets the next event-item of an iterator
        ---------------------------------------------------------------------------

        Returns
        -------
        next event.
        """
        if self.event_id >= len(self.events):
            raise StopIteration
        else:
            self.event_id += 1
            return self.events[self.event_id - 1]
