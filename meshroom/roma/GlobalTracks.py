__version__ = "1.0"

import os 
from pathlib import Path
from meshroom.core import desc
from meshroom.core.utils import DESCRIBER_TYPES
from pyalicevision import parallelization as avpar


class GlobalTracks(desc.CommandLineNode):
    """
Merge the tracks that follow the same point.
Two tracks are close in a view if their observations are within 5 pixels of each other, once the image is
resized to 1280x1280.
- A track whose observations are all close to those of a track at least as long is a duplicate: it is removed.
- Two tracks which are close in all the views they share are merged into one, which covers the views of both.
The other tracks are copied unchanged. The SfMData is only used to read the size of the images.
"""

    category = "Sparse Reconstruction/Tracks"
    size = avpar.DynamicViewsSize("inputSfMData")

    exePath = (Path(__file__).absolute().parent.parent.parent / "python" / "globalTracks.py").as_posix()
    commandLine = "python " + exePath + " {allParams}"

    inputs = [
        desc.File(
            name="inputSfMData",
            label="SfMData",
            description="Input SfMData file.",
            value="",
        ),
        desc.File(
            name="existingTracks",
            label="Tracks File",
            description="Existing tracks to merge",
            value=""
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Output Tracks File",
            description="",
            value="{nodeCacheFolder}/tracks.json"
        )
    ]
