__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import os

import numba as nb
import numpy as np
from numba import jit
from scipy import io


def ChimeraDataCount(fileList, sum_=True):
    """
    Count uint16 samples in each ``.log`` file from its byte size.

    Parameters
    ----------
    fileList : str or list of str
        Chimera ``.log`` paths.
    sum_ : bool, default True
        If True, return the total count; otherwise return a per-file list.

    Returns
    -------
    int or list of int
        Aggregated or per-file sample counts.
    """

    datapoints = []
    if type(fileList) is str:
        fileList = [fileList]

    for datafilename in fileList:
        # Count by file size (uint16 samples) to avoid reading the full file.
        size_bytes = os.path.getsize(datafilename)
        itemsize = np.dtype("<u2").itemsize
        if size_bytes % itemsize != 0:
            raise ValueError(
                f"Invalid .log file size for {datafilename}: "
                f"{size_bytes} is not divisible by {itemsize}."
            )
        datapoints.append(size_bytes // itemsize)
    if sum_:
        datapoints = np.sum(datapoints)
    return datapoints


def ChimeraSamplerate(fileList):
    """
    Read ``ADCSAMPLERATE`` from the ``.mat`` sidecar for the first ``.log`` path.

    Parameters
    ----------
    fileList : str or list of str
        Paths whose companion ``.mat`` shares the same basename.

    Returns
    -------
    float
        Samples per second.
    """

    if type(fileList) is str:
        fileList = [fileList]

    # load information from .mat file associated with each .log file
    matfile = io.loadmat(str(os.path.splitext(fileList[0])[0]))

    sampleRate = np.float64(matfile["ADCSAMPLERATE"][0, 0])

    return sampleRate


def ImportChimeraRaw(datafilename, invert="auto", convert_to_nA=True):
    """
    Function to import Matlab result file from Chimera VC100 device.
    incorporates current corrections defined in the .mat files
    ---------------------------------------------------------------------------

    Parameter
    ----------
    datafilename: string
        path to log-file of Matlab output

    invert: [True, False, 'auto']
        'auto' will detect, if data is positive or negative

    convert_to_nA: bool, Default = True
        convert signals to nano Ampere

    Returns
    -------
    output: dict
        dictionary of necessary information including raw currents, bias voltage and sampleRate
    """
    # load information from .mat file associated with each .log file
    matfile = io.loadmat(str(os.path.splitext(datafilename)[0]))

    # load actual data from .log file
    data = np.fromfile(datafilename, np.dtype("<u2"))

    samplerate = np.float64(matfile["ADCSAMPLERATE"][0, 0])
    TIAgain = np.int32(matfile["SETUP_TIAgain"][0, 0])
    preADCgain = np.float64(matfile["SETUP_preADCgain"][0, 0])
    currentoffset = np.float64(matfile["SETUP_pAoffset"][0, 0])
    ADCvref = np.float64(matfile["SETUP_ADCVREF"][0, 0])
    ADCbits = np.int32(matfile["SETUP_ADCBITS"][0, 0])
    closedloop_gain = float(TIAgain * preADCgain)

    # recalculate currents read by Chimera VC100
    data = recalculateCurrents(
        data,
        samplerate,
        TIAgain,
        preADCgain,
        currentoffset,
        ADCvref,
        ADCbits,
        closedloop_gain,
        convert_to_nA,
    )
    if convert_to_nA:
        unit = "nA"
    else:
        unit = "A"

    if invert == "auto":
        mean = np.mean(data)
        invert = mean != np.abs(mean)
    if invert:
        data = data * -1
    experiment_time = data.size / np.float64(samplerate)

    output = {
        "sweepData": data,
        "biasVoltage": np.float64(matfile["SETUP_biasvoltage"][0, 0]),
        "sampleRate": samplerate,
        "type": "ChimeraRaw",
        "unit": unit,
        "filename": datafilename,
        "time": experiment_time,
        "closedloop_gain": closedloop_gain,
    }

    return output


@jit(nopython=True, cache=True)
def recalculateCurrents(
    data: nb.uint16[:],
    samplerate: nb.float64,
    TIAgain: nb.int32,
    preADCgain: nb.float64,
    currentoffset: nb.float64,
    ADCvref: nb.float64,
    ADCbits: nb.int32,
    closedloop_gain: nb.float64,
    convert_to_nA: nb.boolean,
):
    """
    Optimized function to calculate actual currents from 16 bit unsigned
    integers stored in Matlab file.
    ---------------------------------------------------------------------------
    """
    bitmask = 65535 - (2 ** (16 - ADCbits) - 1)
    data = -ADCvref + (2 * ADCvref) * (data & bitmask) / 65536
    data = data / closedloop_gain + currentoffset
    if convert_to_nA:
        data = data * 1e9

    return data
