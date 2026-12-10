"""
RomaPoseFilter: drop keyframe <-> photo pairs whose photo shows another part of the scene.

For each keyframe, the landmarks of every candidate photo (from the photo reconstruction) are carried
into the keyframe through the photo -> keyframe RoMa warp. The photos then vote on the keyframe pose
(see :mod:`poseConsensus`); only the photos agreeing with a clear winner are kept, with their input filter
entry (GeometricFilterEstimating's fundamental matrix and threshold) unchanged. Output files follow
GeometricFilterEstimating's ``matches_<N>.json`` format so RomaSampler reads them unchanged.
"""
import json
import logging
import os

import h5py
import hdf5plugin  # noqa: F401  (registers the archive compression filters)
import numpy as np

from poseConsensus import ConsensusParams, Links, decide, links_from_warp

FAILED_STATUSES = ("no_winner", "no_hypothesis", "no_intrinsic")


def _pinhole(data, intrinsic_id):
    """Pinhole intrinsic of the given id, or None when missing or not a pinhole model."""
    from pyalicevision import camera as avcamera

    ptr = data.getIntrinsicSharedPtr(intrinsic_id)
    if ptr is None:
        return None
    return avcamera.Pinhole.cast(ptr)


def load_reference(path):
    """
    Read the photo reconstruction.

    Args:
        path (str): Reference SfMData with poses, intrinsics and landmarks.

    Returns:
        dict[int, dict]: Per posed photo: ``obs_pixels`` (N, 2) and ``obs_points`` (N, 3).
    """
    from pyalicevision import sfmData as avsfmData
    from pyalicevision import sfmDataIO as avsfmDataIO

    data = avsfmData.SfMData()
    if not avsfmDataIO.load(data, path, avsfmDataIO.ALL):
        raise RuntimeError(f"Cannot load reference sfmData {path}")

    photos = {}
    for view_id, view in data.getViews().items():
        if data.isPoseDefined(view):
            photos[int(view_id)] = {"pixels": [], "points": []}

    for _, landmark in data.getLandmarks().items():
        X = np.array(landmark.getX(), dtype=np.float64).reshape(3)
        for view_id, observation in landmark.getMapObservations().items():
            photo = photos.get(int(view_id))
            if photo is not None:
                photo["pixels"].append(np.array(observation.getCoordinates(), dtype=np.float64).reshape(2))
                photo["points"].append(X)

    for photo in photos.values():
        photo["obs_pixels"] = np.array(photo.pop("pixels"), dtype=np.float64).reshape(-1, 2)
        photo["obs_points"] = np.array(photo.pop("points"), dtype=np.float64).reshape(-1, 3)
    logging.info(f"Reference: {len(photos)} posed photos")
    return photos


def load_keyframe_intrinsics(path):
    """
    Read the intrinsic of every view of the input SfMData.

    Args:
        path (str): Input SfMData (keyframes and photos).

    Returns:
        dict[int, Pinhole | None]: Pinhole intrinsic per view, None when missing or not a pinhole.
    """
    from pyalicevision import sfmData as avsfmData
    from pyalicevision import sfmDataIO as avsfmDataIO

    data = avsfmData.SfMData()
    if not avsfmDataIO.load(data, path, avsfmDataIO.VIEWS | avsfmDataIO.INTRINSICS):
        raise RuntimeError(f"Cannot load input sfmData {path}")
    return {int(view_id): _pinhole(data, view.getIntrinsicId()) for view_id, view in data.getViews().items()}


def undistort(intrinsic, pixels):
    """Undistorted pixels (N, 2) of raw keyframe pixels, through the AliceVision intrinsic."""
    if len(pixels) == 0 or not intrinsic.hasDistortion():
        return pixels
    out = np.empty_like(pixels)
    for i, p in enumerate(pixels):
        out[i] = np.array(intrinsic.getUndistortedPixel(p.reshape(2, 1)), dtype=np.float64).reshape(2)
    return out


def filter_keyframe(key_id, photo_entries, photo_links, K_key, params):
    """
    Decide which photos of a keyframe are kept.

    Kept pairs keep their input entry (fundamental matrix and threshold of the geometric filter): the vote only
    selects photos. The links are too noisy (10-20 px) for a fundamental matrix derived from the voted pose.

    Args:
        key_id (int): Keyframe view id.
        photo_entries (dict[tuple[int, int], dict]): Input filter entries of the keyframe's photo pairs.
        photo_links (dict[int, Links]): Undistorted links per candidate photo.
        K_key (numpy.ndarray): (3, 3) keyframe calibration.
        params (ConsensusParams): Vote thresholds.

    Returns:
        tuple[dict, dict]: Input entries of the kept pairs, and the keyframe's report.
    """
    decision = decide(photo_links, K_key, params)
    entries = {}
    if decision.pose is not None:
        entries = {pair: entry for pair, entry in photo_entries.items()
                   if (pair[1] if pair[0] == key_id else pair[0]) in decision.kept}

    photos = sorted(photo_links)
    report = {
        "status": decision.status,
        "kept": sorted(decision.kept),
        "dropped": [p for p in photos if p not in decision.kept],
        "inconclusive": sorted(decision.inconclusive),
        "links": {str(p): len(photo_links[p]) for p in photos},
        "support": {str(p): int(n) for p, n in sorted(decision.support.items())},
        "winner": decision.winner,
        "hypotheses": {str(p): supporters for p, supporters in sorted(decision.hypotheses.items())},
    }
    return entries, report


def _load_filters(filtersFolder):
    from sampler import load_filters

    entries = {}
    for entry in load_filters(filtersFolder):
        entries[(int(entry[0][0]), int(entry[0][1]))] = entry[1]
    return entries


def compute_pose_filter(inputSfMData, referenceSfMData, warpArchive, confidenceArchive, filtersFolder,
                        masksFolders, masksExtension, outputFolder, minConfidence, reprojectionThreshold,
                        minLinksPerHypothesis, minSupportInliers, minSupportRatio, minSupportingPhotos,
                        rangeIteration, rangeBlocksCount):
    """
    Filter the keyframe <-> photo pairs of one block of keyframes and write ``matches_<rangeIteration>.json``
    and ``report_<rangeIteration>.json`` in ``outputFolder``.

    Pairs that are not keyframe <-> photo are copied unchanged by block 0. Keyframes are the views of the
    input filters that have no pose in the reference; photos are the posed reference views.
    """
    from common import get_imageinfos_from_sfmdata
    from masker import load_mask, parse_masks_folders
    from pyalicevision import system as avsys

    params = ConsensusParams(reprojection_threshold=reprojectionThreshold,
                             min_links_per_hypothesis=minLinksPerHypothesis, min_support_inliers=minSupportInliers,
                             min_support_ratio=minSupportRatio, min_supporting_photos=minSupportingPhotos)
    filters = _load_filters(filtersFolder)
    photos = load_reference(referenceSfMData)

    by_key = {}
    passthrough = {}
    for pair, entry in filters.items():
        is_photo = [v in photos for v in pair]
        if is_photo[0] != is_photo[1]:
            key = pair[1] if is_photo[0] else pair[0]
            by_key.setdefault(key, {})[pair] = entry
        else:
            passthrough[pair] = entry

    keys = sorted(by_key)
    valid, start, end = avsys.rangeComputation(rangeIteration, rangeBlocksCount, len(keys))
    keys = keys[start:end] if valid else []
    logging.info(f"Processing {len(keys)} keyframes in block {rangeIteration}/{rangeBlocksCount}")

    output = dict(passthrough) if rangeIteration == 0 else {}
    report = {}
    if keys:
        infos = get_imageinfos_from_sfmdata(inputSfMData)
        intrinsics = load_keyframe_intrinsics(inputSfMData)
        folders = parse_masks_folders(masksFolders)
        mask_cache = {}

        def get_mask(view_id, width, height):
            if not folders or view_id not in infos:
                return None
            cache_key = (view_id, width, height)
            if cache_key not in mask_cache:
                mask_cache[cache_key] = load_mask(folders, masksExtension, infos[view_id], width, height)
            return mask_cache[cache_key]

        with h5py.File(warpArchive, "r") as f_warp, h5py.File(confidenceArchive, "r") as f_conf:
            opposite = [f"{p}_{k}" for k in keys for pair in by_key[k] for p in pair if p != k]
            if not any(name in f_warp and name in f_conf for name in opposite):
                raise RuntimeError("No photo -> keyframe warps found: enable 'Store Opposite Direction' "
                                   "on RomaMatcher")

            for key in keys:
                entries = by_key[key]
                candidates = sorted({p for pair in entries for p in pair if p != key})
                intrinsic = intrinsics.get(key)
                if intrinsic is None or key not in infos:
                    logging.warning(f"Keyframe {key}: no pinhole intrinsic, all its photo pairs are dropped")
                    report[str(key)] = {"status": "no_intrinsic", "kept": [], "dropped": candidates,
                                        "inconclusive": [], "links": {}, "support": {}, "winner": None,
                                        "hypotheses": {}}
                    continue

                key_size = (infos[key].width, infos[key].height)
                links = {}
                for photo in candidates:
                    name = f"{photo}_{key}"
                    if name not in f_warp or name not in f_conf or photo not in infos:
                        links[photo] = Links(pixels=np.empty((0, 2)), points=np.empty((0, 3)))
                        continue
                    warp = f_warp[name][()].astype(np.float32)
                    confidence = f_conf[name][()].astype(np.float32) / 255.0
                    h, w = warp.shape[0], warp.shape[1]
                    raw = links_from_warp(photos[photo]["obs_pixels"], photos[photo]["obs_points"], warp,
                                          confidence, (infos[photo].width, infos[photo].height), key_size,
                                          minConfidence, get_mask(photo, w, h), get_mask(key, w, h))
                    links[photo] = Links(pixels=undistort(intrinsic, raw.pixels), points=raw.points)

                kept, key_report = filter_keyframe(key, entries, links, np.array(intrinsic.K(), dtype=np.float64),
                                                   params)
                if key_report["status"] in FAILED_STATUSES:
                    logging.warning(f"Keyframe {key}: {key_report['status']}, all its photo pairs are dropped")
                else:
                    logging.info(f"Keyframe {key}: kept {key_report['kept']}, dropped {key_report['dropped']}")
                output.update(kept)
                report[str(key)] = key_report

    os.makedirs(outputFolder, exist_ok=True)
    with open(os.path.join(outputFolder, f"matches_{rangeIteration}.json"), "w") as f:
        json.dump([[list(pair), entry] for pair, entry in output.items()], f)
    with open(os.path.join(outputFolder, f"report_{rangeIteration}.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(prog='romaPoseFilter')
    parser.add_argument('--inputSfMData', type=str, required=True)
    parser.add_argument('--referenceSfMData', type=str, required=True)
    parser.add_argument('--warpArchive', type=str, required=True)
    parser.add_argument('--confidenceArchive', type=str, required=True)
    parser.add_argument('--filtersFolder', type=str, required=True)
    parser.add_argument('--masksFolders', nargs='*', default=[])
    parser.add_argument('--masksExtension', type=str, default='exr')
    parser.add_argument('--outputFolder', type=str, required=True)
    parser.add_argument('--minConfidence', type=float, default=0.1)
    parser.add_argument('--reprojectionThreshold', type=float, default=32.0)
    parser.add_argument('--minLinksPerHypothesis', type=int, default=30)
    parser.add_argument('--minSupportInliers', type=int, default=15)
    parser.add_argument('--minSupportRatio', type=float, default=0.5)
    parser.add_argument('--minSupportingPhotos', type=int, default=2)
    parser.add_argument('--verboseLevel', type=str, default='info')
    parser.add_argument('--rangeIteration', type=int, default=0)
    parser.add_argument('--rangeBlocksCount', type=int, default=1)
    args = vars(parser.parse_args())

    levels = {"fatal": logging.CRITICAL, "error": logging.ERROR, "warning": logging.WARNING,
              "info": logging.INFO, "debug": logging.DEBUG, "trace": logging.DEBUG}
    logging.basicConfig(format='[%(asctime)s][%(levelname)s] %(message)s',
                        level=levels.get(args.pop("verboseLevel"), logging.INFO))
    compute_pose_filter(**args)
