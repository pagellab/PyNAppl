__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


class PlottingData:
    """A simple data class to hold all data prepared for plotting."""

    # Initialize empty slots used by ``PlotWorker`` when populating matplotlib data.
    def __init__(self):
        self.clear_axes = True

        self.raw_x = None
        self.raw_y = None
        self.y_label = ""
        self.y_lim = (0, 1)

        self.vlines_positions = None
        self.vlines_labels = None

        self.resampled_x = None
        self.resampled_y = None

        self.threshold_x = None
        self.threshold_y = None
