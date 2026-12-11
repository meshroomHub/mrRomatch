__version__ = "3.1"

import os 
from pathlib import Path
from meshroom.core import desc
from pyalicevision import parallelization as avpar

class RomaMatcher(desc.CommandLineNode):

    category = "Sparse Reconstruction/Dense Matching (RoMa)"
    documentation = """
    Compute ROMA warp and confidence images on a list of images pairs, using the per-image data of one or more RomaPrepare nodes.
    Each unordered pair is computed once; only the listed directions are refined (both when Check Loops is on).
    With Store Opposite Direction, the opposite of every listed direction is refined and written too.
    The RoMa setting (resolutions, number of refinement stages) is the one chosen in RomaPrepare; all the matched views must share it.

    Memory: a background loader reads the views of the job's block ahead of the GPU and keeps their DINO features
    and resized images in RAM (about 25 MB per view in the precise setting, float16). Blocks are counted in image pairs; smaller blocks
    lower the RAM per job.

    The refiners are compiled with torch.compile on Ampere and newer GPUs; the first pair of each job pays the compile time.
    """
    size = avpar.DynamicImagePairsSize('imagePairsList')
    gpu = desc.Level.INTENSIVE
    ram = desc.Level.INTENSIVE

    parallelization = desc.Parallelization(blockSize=400)
    commandLineRange = "--rangeIteration {rangeIteration} --rangeBlocksCount {rangeBlocksCount}"
    

    exePath = (Path(__file__).absolute().parent.parent.parent / "python" / "matcher.py").as_posix()

    commandLine="python "+exePath+" {allParams}"

    inputs = [
        desc.File(
            name="inputSfMData",
            label="SfMData",
            description="Input SfMData file.",
            value="",
        ),
        desc.File(
            name="imagePairsList",
            label="Image Pairs",
            description="Path to a file which contains the list of image pairs to match.",
            value="",
        ),
        desc.ListAttribute(
            name="prepareArchives",
            label="Prepare Archives",
            description="Archives written by RomaPrepare nodes. Each view is looked up in the first archive holding it;\n"
                        "all the matched views must have been prepared with the same RoMa setting.",
            elementDesc=desc.File(
                name="prepareArchive",
                label="Prepare Archive",
                description="Archive written by RomaPrepare.",
                value="",
            ),
            exposed=True,
        ),
        desc.BoolParam(
            name="checkLoops",
            label="Check loop consitency",
            description="Check that there is a consistency between A-B and B-A.",
            value=False
        ),
        desc.FloatParam(
            name="loopThreshold",
            label="Allowed loop error",
            description="Loop consistency max error. The distance between the original coordinates and the back and forth coordinates, in pixels of the warp image.",
            value=3.0,
            range=(0.0, 10.0, 1.0),
            enabled=lambda node: node.checkLoops.value
        ),
        desc.BoolParam(
            name="storeOppositeDirection",
            label="Store Opposite Direction",
            description="Also write the opposite direction of every listed pair (needed by RomaPoseFilter).\n"
                        "Both directions are then refined.",
            value=False
        ),
        desc.BoolParam(
            name="outputCovarianceFlag",
            label="Output covariance",
            description="Output covariance image",
            value=False
        ),
        desc.FloatParam(
            name="minConfidence",
            label="Minimal Confidence",
            description="Minimal confidence threshold under which the output will be zeroed for compression reasons.",
            value=0.02,
            range=(0.0, 1.0, 0.01)
        ),
    ]

    outputs = [
        desc.File(
            name="outputWarpArchive",
            label="Output Warp Archive",
            description="",
            value="{nodeCacheFolder}/warp.h5"
        ),
        desc.File(
            name="outputConfidenceArchive",
            label="Output Confidence Archive",
            description="",
            value="{nodeCacheFolder}/confidence.h5"
        ),
        desc.File(
            name="outputCovarianceArchive",
            label="Output Covariance Archive",
            description="",
            value="{nodeCacheFolder}/covariance.h5",
            enabled=lambda node : node.outputCovarianceFlag.value
        ),
    ]
