"""
Pose consensus between a keyframe and the reconstructed photos it was matched with.

Pure numpy / OpenCV: no file access. A photo gives *links*, i.e. keyframe pixels paired
with the 3D landmarks the photo observes. Each photo with enough links proposes a keyframe
pose; photos vote for the poses their links agree with, and only a clear winner keeps photos.
"""
import logging
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Links:
    """
    Keyframe pixel <-> 3D landmark correspondences coming from one photo.

    Attributes:
        pixels (numpy.ndarray): (N, 2) float64 keyframe pixels.
        points (numpy.ndarray): (N, 3) float64 world points.
    """
    pixels: np.ndarray
    points: np.ndarray

    def __len__(self):
        return int(self.pixels.shape[0])


@dataclass
class Pose:
    """World -> camera pose in the OpenCV convention (``X_cam = R(rvec) X + tvec``)."""
    rvec: np.ndarray
    tvec: np.ndarray


def _empty_links():
    return Links(pixels=np.empty((0, 2)), points=np.empty((0, 3)))


def links_from_warp(obs_pixels, obs_points, warp, confidence, photo_size, key_size, min_confidence,
                    photo_mask, key_mask):
    """
    Turn the landmark observations of a photo into keyframe links through the photo -> keyframe warp.

    Lookups use the nearest-lower warp cell (``floor(x / W_photo * w)``); links are dropped, never
    clipped, when the cell or its destination falls outside the images.

    Args:
        obs_pixels (numpy.ndarray): (N, 2) observation pixels in the full-resolution photo.
        obs_points (numpy.ndarray): (N, 3) landmark positions of these observations.
        warp (numpy.ndarray): (h, w, >=2) photo -> keyframe warp, normalized [0, 1] coordinates.
        confidence (numpy.ndarray): (h, w) or (h, w, 1) confidence in [0, 1].
        photo_size (tuple[int, int]): (width, height) of the photo.
        key_size (tuple[int, int]): (width, height) of the keyframe.
        min_confidence (float): Links below this confidence are dropped.
        photo_mask (numpy.ndarray | None): (h, w) mask of the photo at warp size, 0 = masked.
        key_mask (numpy.ndarray | None): (h, w) mask of the keyframe at warp size, 0 = masked.

    Returns:
        Links: Raw (distorted) full-resolution keyframe pixels and their 3D points.
    """
    obs_pixels = np.asarray(obs_pixels, dtype=np.float64).reshape(-1, 2)
    obs_points = np.asarray(obs_points, dtype=np.float64).reshape(-1, 3)
    if obs_pixels.shape[0] == 0:
        return _empty_links()

    h, w = warp.shape[0], warp.shape[1]
    confidence = confidence.reshape(h, w)
    photo_w, photo_h = photo_size
    key_w, key_h = key_size

    ix = np.floor(obs_pixels[:, 0] / photo_w * w).astype(np.int64)
    iy = np.floor(obs_pixels[:, 1] / photo_h * h).astype(np.int64)
    valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ix_c = np.clip(ix, 0, w - 1)
    iy_c = np.clip(iy, 0, h - 1)

    valid &= confidence[iy_c, ix_c] >= min_confidence
    if photo_mask is not None:
        valid &= photo_mask[iy_c, ix_c] != 0

    u = warp[iy_c, ix_c, 0].astype(np.float64)
    v = warp[iy_c, ix_c, 1].astype(np.float64)
    valid &= (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
    if key_mask is not None:
        kx = np.clip(np.floor(u * w).astype(np.int64), 0, w - 1)
        ky = np.clip(np.floor(v * h).astype(np.int64), 0, h - 1)
        valid &= key_mask[ky, kx] != 0

    pixels = np.column_stack([u * key_w, v * key_h])
    return Links(pixels=pixels[valid], points=obs_points[valid])


def inlier_mask(pose, links, K, threshold):
    """
    Links that reproject within ``threshold`` pixels under ``pose`` and lie in front of the camera.

    Args:
        pose (Pose): Keyframe pose.
        links (Links): Undistorted keyframe pixels and their 3D points.
        K (numpy.ndarray): (3, 3) keyframe calibration.
        threshold (float): Reprojection threshold in pixels.

    Returns:
        numpy.ndarray: (N,) bool.
    """
    if len(links) == 0:
        return np.zeros(0, dtype=bool)
    R, _ = cv2.Rodrigues(np.asarray(pose.rvec, dtype=np.float64))
    cam = links.points @ R.T + np.asarray(pose.tvec, dtype=np.float64).reshape(1, 3)
    depth = cam[:, 2]
    front = depth > 1e-9
    safe = np.where(front, depth, 1.0)
    proj = (cam[:, :2] / safe[:, None]) @ K[:2, :2].T + K[:2, 2]
    err = np.linalg.norm(proj - links.pixels, axis=1)
    return front & (err <= threshold)


def solve_hypothesis(links, K, reprojection_threshold, min_links):
    """
    Robust keyframe pose from the links of one photo.

    Args:
        links (Links): Undistorted keyframe pixels and their 3D points.
        K (numpy.ndarray): (3, 3) keyframe calibration.
        reprojection_threshold (float): RANSAC threshold in pixels.
        min_links (int): Fewer links than this give no hypothesis.

    Returns:
        Pose | None: The pose, or None when there are too few links or inliers.
    """
    if len(links) < max(min_links, 4):
        return None
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            links.points.astype(np.float64), links.pixels.astype(np.float64), K, None,
            reprojectionError=float(reprojection_threshold), iterationsCount=1000, confidence=0.999,
            flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error as e:
        # SQPnP raises on a degenerate point set, e.g. links (or the RANSAC consensus) bunched in a few
        # pixels: no reliable pose can come from them.
        logging.debug(f"No pose from {len(links)} links: {e}")
        return None
    if not ok or inliers is None or len(inliers) < min_links // 2:
        return None
    pose = Pose(rvec=rvec.reshape(3), tvec=tvec.reshape(3))
    if inlier_mask(pose, links, K, reprojection_threshold).sum() < min_links // 2:
        return None
    return pose


@dataclass
class ConsensusParams:
    """
    Thresholds of the photo vote (pixels are full-resolution keyframe pixels).

    Attributes:
        reprojection_threshold (float): Max reprojection error of an inlier link.
        min_links_per_hypothesis (int): A photo needs this many links to propose a pose.
        min_support_inliers (int): A photo supports a pose with at least this many inlier links;
            photos with fewer links are inconclusive.
        min_support_ratio (float): ... and at least this share of its links.
        min_supporting_photos (int): With several candidates, the winner needs this many supporters.
    """
    reprojection_threshold: float = 8.0
    min_links_per_hypothesis: int = 30
    min_support_inliers: int = 15
    min_support_ratio: float = 0.3
    min_supporting_photos: int = 2


@dataclass
class Decision:
    """
    Outcome of the vote for one keyframe.

    Attributes:
        status (str): ``"kept"``, ``"single"``, ``"no_winner"`` or ``"no_hypothesis"``.
        pose (Pose | None): Refined winning pose.
        kept (set[int]): Photos to keep.
        inconclusive (set[int]): Photos with too few links to be judged (dropped).
        support (dict[int, int]): Inlier links per photo under the winning pose.
        winner (int | None): Photo whose pose won.
        hypotheses (dict[int, list[int]]): Supporting photos of each photo's pose, for the report.
    """
    status: str
    pose: Pose | None = None
    kept: set = None
    inconclusive: set = None
    support: dict = None
    winner: int | None = None
    hypotheses: dict = None

    def __post_init__(self):
        self.kept = set() if self.kept is None else self.kept
        self.inconclusive = set() if self.inconclusive is None else self.inconclusive
        self.support = {} if self.support is None else self.support
        self.hypotheses = {} if self.hypotheses is None else self.hypotheses


def _support(pose, links, K, params):
    """Inlier count per photo, and the photos that support ``pose``."""
    counts = {}
    supporters = set()
    for photo, photo_links in links.items():
        if len(photo_links) == 0:
            counts[photo] = 0
            continue
        n_in = int(inlier_mask(pose, photo_links, K, params.reprojection_threshold).sum())
        counts[photo] = n_in
        if n_in >= params.min_support_inliers and n_in / len(photo_links) >= params.min_support_ratio:
            supporters.add(photo)
    return counts, supporters


def _refine(pose, links, supporters, K, params):
    """Refine ``pose`` on the inlier links of all supporting photos."""
    pixels, points = [], []
    for photo in supporters:
        mask = inlier_mask(pose, links[photo], K, params.reprojection_threshold)
        pixels.append(links[photo].pixels[mask])
        points.append(links[photo].points[mask])
    rvec, tvec = cv2.solvePnPRefineLM(np.vstack(points), np.vstack(pixels), K, None,
                                      pose.rvec.reshape(3, 1).copy(), pose.tvec.reshape(3, 1).copy())
    return Pose(rvec=rvec.reshape(3), tvec=tvec.reshape(3))


def decide(links, K, params):
    """
    Vote among the candidate photos of a keyframe.

    Each photo with enough links proposes a pose; a photo supports a pose when enough of its links
    agree with it. The pose supported by the most photos wins if it is a clear winner: at least
    ``min_supporting_photos`` supporters (with several candidates), kept after refinement, and strictly
    more supporters than any pose supported by a different group of photos (one with a photo outside the
    winner's supporters). Link counts only order poses with the same supporters, never groups.

    Args:
        links (dict[int, Links]): One entry per candidate photo (possibly empty), undistorted pixels.
        K (numpy.ndarray): (3, 3) keyframe calibration.
        params (ConsensusParams): Thresholds.

    Returns:
        Decision: The kept photos; nothing is kept without a clear winner.
    """
    inconclusive = {p for p, l in links.items() if len(l) < params.min_support_inliers}
    hypotheses = {}
    for photo, photo_links in links.items():
        if photo in inconclusive:
            continue
        pose = solve_hypothesis(photo_links, K, params.reprojection_threshold, params.min_links_per_hypothesis)
        if pose is not None:
            hypotheses[photo] = pose
    if not hypotheses:
        return Decision("no_hypothesis", inconclusive=inconclusive)

    scored = []
    for photo, pose in hypotheses.items():
        counts, supporters = _support(pose, links, K, params)
        total = sum(counts[p] for p in supporters)
        scored.append((len(supporters), total, photo, pose, supporters))
    report = {photo: sorted(supporters) for _, _, photo, _, supporters in scored}

    def failed():
        return Decision("no_winner", inconclusive=inconclusive, hypotheses=report)

    single = len(links) == 1
    if single:
        n_win, _, winner, pose, winners = scored[0]
        if winner not in winners:
            return failed()
        required = 1
    else:
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        n_win, _, winner, pose, winners = scored[0]
        competitor = next((s for s in scored[1:] if s[4] - winners), None)
        required = params.min_supporting_photos
        if n_win < required or (competitor is not None and n_win <= competitor[0]):
            return failed()

    pose = _refine(pose, links, winners, K, params)
    counts, supporters = _support(pose, links, K, params)
    kept = supporters - inconclusive
    if len(kept) < required or (single and winner not in kept):
        return failed()
    return Decision("single" if single else "kept", pose=pose, kept=kept, inconclusive=inconclusive,
                    support=counts, winner=winner, hypotheses=report)


def fundamental(K_ref, R_ref, t_ref, K_other, R_other, t_other):
    """
    Fundamental matrix mapping a reference pixel to its epipolar line in the other image.

    Poses are world -> camera (``X_cam = R X + t``); ``line_other = F @ [x_ref, y_ref, 1]``.

    Returns:
        numpy.ndarray: (3, 3) F.
    """
    R = R_other @ R_ref.T
    t = np.asarray(t_other, dtype=np.float64).reshape(3) - R @ np.asarray(t_ref, dtype=np.float64).reshape(3)
    tx = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])
    return np.linalg.inv(K_other).T @ tx @ R @ np.linalg.inv(K_ref)
