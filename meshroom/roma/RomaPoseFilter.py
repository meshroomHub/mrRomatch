__version__ = "1.0"

from pathlib import Path
from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL
from pyalicevision import parallelization as avpar


class RomaPoseFilter(desc.CommandLineNode):

    category = "ROMA"
    documentation = """
    Drop keyframe <-> photo pairs whose photo shows another part of the scene, using the photo reconstruction.
    For each keyframe, the landmarks of every candidate photo are carried into the keyframe through the
    photo -> keyframe warp; each photo proposes a keyframe pose and the photos vote. Only the photos agreeing
    with a clear winner are kept, with a fundamental matrix derived from the poses. Without a clear winner,
    all the keyframe's photo pairs are dropped. Other pairs are copied unchanged.

    Place it after GeometricFilterEstimating and connect its output to the filtersFolder of RomaSampler.
    RomaMatcher must run with Store Opposite Direction. The photos must have the same view ids in both SfMData.
    A report_<N>.json lists, per keyframe, the kept, dropped and inconclusive photos.
    """
    size = avpar.DynamicViewsSize('inputSfMData')

    parallelization = desc.Parallelization(blockSize=40)
    commandLineRange = "--rangeIteration {rangeIteration} --rangeBlocksCount {rangeBlocksCount}"

    exePath = (Path(__file__).absolute().parent.parent.parent / "python" / "poseFilter.py").as_posix()
    commandLine = "python " + exePath + " {allParams}"

    inputs = [
        desc.File(
            name="inputSfMData",
            label="SfMData",
            description="SfMData with all the matched views (keyframes and photos); gives the keyframe intrinsics.",
            value="",
        ),
        desc.File(
            name="referenceSfMData",
            label="Reference SfMData",
            description="Photo reconstruction, with poses, intrinsics and landmarks.",
            value="",
        ),
        desc.File(
            name="warpArchive",
            label="Warp Archive",
            description="RomaMatcher warp archive, written with Store Opposite Direction.",
            value="",
        ),
        desc.File(
            name="confidenceArchive",
            label="Confidence Archive",
            description="RomaMatcher confidence archive.",
            value="",
        ),
        desc.File(
            name="filtersFolder",
            label="Filters Folder",
            description="GeometricFilterEstimating output (matches_<N>.json).",
            value="",
        ),
        desc.ListAttribute(
            name="masksFolders",
            label="Masks Folders",
            description="Optional folders of segmentation masks (0 = masked). Masked landmarks are not used.",
            elementDesc=desc.File(
                name="masksFolder",
                label="Masks Folder",
                description="",
                value="",
            ),
            exposed=True,
        ),
        desc.ChoiceParam(
            name="masksExtension",
            label="Mask File Extension",
            description="Mask file extension.",
            value="exr",
            values=["exr", "png", "jpg"],
            exclusive=True,
        ),
        desc.FloatParam(
            name="minConfidence",
            label="Minimal Confidence",
            description="Landmarks whose warp confidence is below this are not used.",
            value=0.1,
            range=(0.0, 1.0, 0.01),
        ),
        desc.FloatParam(
            name="reprojectionThreshold",
            label="Reprojection Threshold",
            description="Maximal reprojection error of a link agreeing with a pose, in keyframe pixels.",
            value=8.0,
            range=(0.5, 50.0, 0.5),
        ),
        desc.IntParam(
            name="minLinksPerHypothesis",
            label="Min Links Per Hypothesis",
            description="A photo needs this many links to propose a keyframe pose.",
            value=30,
            range=(4, 500, 1),
        ),
        desc.IntParam(
            name="minSupportInliers",
            label="Min Support Inliers",
            description="A photo supports a pose with at least this many agreeing links.\n"
                        "Photos with fewer links are inconclusive and dropped.",
            value=15,
            range=(1, 500, 1),
        ),
        desc.FloatParam(
            name="minSupportRatio",
            label="Min Support Ratio",
            description="A photo supports a pose when at least this share of its links agree with it.",
            value=0.3,
            range=(0.0, 1.0, 0.05),
        ),
        desc.IntParam(
            name="minSupportingPhotos",
            label="Min Supporting Photos",
            description="With several candidate photos, the winning pose needs this many supporting photos.",
            value=2,
            range=(1, 10, 1),
        ),
        desc.FloatParam(
            name="epipolarThreshold",
            label="Epipolar Threshold",
            description="Threshold written with each fundamental matrix, in pixels. 0 keeps the geometric filter's threshold.",
            value=0.0,
            range=(0.0, 20.0, 0.5),
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            values=VERBOSE_LEVEL,
            value="info",
        ),
    ]

    outputs = [
        desc.File(
            name="outputFolder",
            label="Filters Folder",
            description="matches_<N>.json filters for RomaSampler, and report_<N>.json.",
            value="{nodeCacheFolder}",
        ),
    ]
