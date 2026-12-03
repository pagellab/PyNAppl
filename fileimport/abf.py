__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import mmap
import struct

import numpy as np
import pyabf


def AbfDataCount(fileList, sum_=True):
    """
    Determine the number of datapoints in all given abf files
    ---------------------------------------------------------------------------
    """

    datapoints = []
    if type(fileList) is str:
        fileList = [fileList]

    for datafilename in fileList:
        # load information from .mat file associated with each .log file
        abf = pyabf.ABF(datafilename, loadData=False)
        # load actual data from .log file
        datapoints.append(abf.sweepPointCount)
    if sum_:
        datapoints = np.sum(datapoints)
    return datapoints


def AbfSamplerate(fileList, sum_=True):
    """
    Determine the sample rate of a given abf file or file slist
    (assuming identical sample rates!)
    ---------------------------------------------------------------------------
    """

    if type(fileList) is str:
        fileList = [fileList]

    abf = pyabf.ABF(fileList[0], loadData=False)

    return abf.sampleRate


def ImportAbfRaw(datafilename, invert="auto"):
    """
    Function to import Matlab result file from Chimera VC100 device.
    incorporates current corrections defined in the .mat files
    ---------------------------------------------------------------------------

    Parameter
    ----------
    datafilename: string
        path to log-file of Matlab output

    invert: [True, False, 'auto']
        'auto' will detect, if data is positive or negative and invert data
        so that the current is positive

    Returns
    -------
    output: dict
        dictionary of necessary information including raw currents, bias voltage and sampleRate
    """

    abf = pyabf.ABF(datafilename)
    abf.setSweep(0)

    experiment_time = abf.sweepY.size / np.float64(abf.sampleRate)
    data = abf.sweepY

    if invert == "auto":
        mean = np.mean(data)
        invert = mean != np.abs(mean)
    if invert:
        data = data * -1

    output = {
        "sweepData": data,
        "biasVoltage": False,
        "sampleRate": abf.sampleRate,
        "type": "Abf1",
        "unit": abf.adcUnits[0],
        "filename": datafilename,
        "time": experiment_time,
        "closedloop_gain": False,
    }
    return output


def writeABF1(pp, filename, chunkSize=2**28, verbose=False):
    """
    Create an ABF1 file from scratch and write it to disk.
    Files created with this function are compatible with MiniAnalysis.
    Data is expected to be a 2D numpy array (each row is a sweep).
    ---------------------------------------------------------------------------

    Parameter
    ----------
    pp: Pyporedata
        data to be stored into abf file

    filename: string
        path to abf file to be written

    chunkSize: int, default = 2**28
        size of sweep data chunks to be written to the abf file in bytes

    verbose: bool, default = False
        if True, information is printed to the console

    """

    # constants for ABF1 files
    BLOCKSIZE = 512
    HEADER_BLOCKS = 4

    # determine dimensions of data
    sweepPointCount = pp.data.size

    chunkSize = int(chunkSize)

    # predict how large our file must be and create a byte array of that size
    bytesPerPoint = 2
    dataBlocks = int(sweepPointCount * bytesPerPoint / BLOCKSIZE) + 1

    # These ADC adjustments are used for integer conversion. It's a good idea
    # to populate these with non-zero values even when using float32 notation
    # to avoid divide-by-zero errors when loading ABFs.

    fSignalGain = 1  # always 1
    fADCProgrammableGain = 1  # always 1
    lADCResolution = 2**15  # 16-bit signed = +/- 32768

    # determine the peak data deviation from zero
    maxVal = np.max((pp.data.max(), -pp.data.min()))

    # set the scaling factor to be the biggest allowable to accommodate the data
    fInstrumentScaleFactor = 100
    for i in range(10):
        fInstrumentScaleFactor /= 10
        fADCRange = 10
        valueScale = lADCResolution / fADCRange * fInstrumentScaleFactor
        maxDeviationFromZero = 32767 / valueScale
        if maxDeviationFromZero >= maxVal:
            break

    # prepare units as a space-padded 8-byte string
    unitString = pp.unit
    while len(unitString) < 8:
        unitString = unitString + " "

    if verbose:
        print("creating bytearray")

    with open(filename, "wb") as f:
        file_size = sweepPointCount * 2 + BLOCKSIZE * HEADER_BLOCKS
        f.truncate(file_size)

    if verbose:
        print("creating header")

    with open(filename, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        memview = memoryview(m)

        # populate only the useful header data values
        struct.pack_into("4s", memview, 0, b"ABF ")  # fFileSignature
        struct.pack_into("f", memview, 4, 1.3)  # fFileVersionNumber
        struct.pack_into("h", memview, 8, 5)  # nOperationMode (5 is episodic)
        struct.pack_into("q", memview, 10, sweepPointCount)  # lActualAcqLength
        struct.pack_into("q", memview, 16, 1)  # lActualEpisodes
        struct.pack_into("q", memview, 40, HEADER_BLOCKS)  # lDataSectionPtr
        struct.pack_into("h", memview, 100, 0)  # nDataFormat is 1 for float32
        struct.pack_into("h", memview, 120, 1)  # nADCNumChannels
        struct.pack_into("f", memview, 122, 1e6 / pp.sampleRate)  # fADCSampleInterval
        struct.pack_into("q", memview, 138, sweepPointCount)  # lNumSamplesPerEpisode

        # store the scale data in the header
        struct.pack_into("i", memview, 252, lADCResolution)
        struct.pack_into("f", memview, 244, fADCRange)
        for i in range(16):
            struct.pack_into("f", memview, 922 + i * 4, fInstrumentScaleFactor)
            struct.pack_into("f", memview, 1050 + i * 4, fSignalGain)
            struct.pack_into("f", memview, 730 + i * 4, fADCProgrammableGain)
            struct.pack_into("8s", memview, 602 + i * 8, unitString.encode())

        if verbose:
            print("packing bytes into bytearray")

        # fill data portion with scaled data from signal
        dataByteOffset = BLOCKSIZE * HEADER_BLOCKS

        writeSweep(
            pp.data * valueScale,
            dataByteOffset,
            memview,
            bytesPerPoint,
            chunkSize,
            verbose=True,
        )


def writeSweep(
    sweepSignal,
    dataByteOffset,
    byte_array,
    bytesPerPoint,
    chunkSize=False,
    verbose=False,
):
    """
    write signal sweep to a buffer chunkwise
    ---------------------------------------------------------------------------

    Parameter
    ----------
    sweepSignal: numpy.ndarray
        data to be stored into abf file

    dataByteOffset: int
        fixed number of header-bytes to skip before entering data to abf files

    byte_array: memoryview or bytearray
        buffer to write the data into

    bytesPerPoint: int
        size of datapoints in byte (default this will be 2 for data stored as
        short integers

    chunkSize: int, default = False
        size of sweep data chunks to be written to the abf file in bytes. If
        False, data is written in one chunk

    verbose: bool, default = False
        if True, information is printed to the console

    """
    sweepPointCount = sweepSignal.size
    chunkCount = 1
    if not chunkSize:
        chunkSize = sweepPointCount
    for chunkByteOffset in range(0, sweepPointCount, chunkSize):
        if verbose:
            print(
                "writing chunk",
                chunkCount,
                "of",
                int(np.ceil(sweepPointCount / chunkSize)),
                end="\r",
            )
        chunkCount += 1
        sweepChunk = sweepSignal[chunkByteOffset : chunkByteOffset + chunkSize]
        struct.pack_into(
            "=%sh" % sweepChunk.size,
            byte_array,
            dataByteOffset + chunkByteOffset * bytesPerPoint,
            *sweepChunk.astype("h").flatten("C"),
        )
    if verbose:
        print()
