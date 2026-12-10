"""Synthetic scenes for the pose consensus tests."""
import cv2
import numpy as np

from poseConsensus import Links, Pose

K = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])
TWIN_OFFSET = np.array([100.0, 0.0, 0.0])


def make_pose(rvec, center):
    """World -> camera pose from a rotation vector and a camera centre."""
    rvec = np.asarray(rvec, dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    tvec = -R @ np.asarray(center, dtype=np.float64)
    return Pose(rvec=rvec, tvec=tvec)


def camera_center(pose):
    R, _ = cv2.Rodrigues(pose.rvec)
    return -R.T @ pose.tvec


def project(K, pose, points):
    pixels, _ = cv2.projectPoints(points, pose.rvec, pose.tvec, K, None)
    return pixels.reshape(-1, 2)


def make_scene(seed=0, n=200):
    """A keyframe looking at a box of points around z = 10, and a twin place."""
    rng = np.random.default_rng(seed)
    points_a = np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-2, 2, n), rng.uniform(5, 15, n)])
    pose = make_pose([0.05, -0.1, 0.02], [0.3, -0.2, -0.5])
    return {"K": K, "pose": pose, "points_a": points_a, "points_b": points_a + TWIN_OFFSET}


def planar_points(seed=0, n=150):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-2, 2, n), np.full(n, 10.0)])


def right_links(scene, n, seed):
    """Links of a photo of the right place: true projections of points_a."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(scene["points_a"]), n, replace=n > len(scene["points_a"]))
    points = scene["points_a"][idx] + rng.normal(0, 1e-3, (n, 3))
    return Links(pixels=project(scene["K"], scene["pose"], points), points=points)


def wrong_links(scene, n, seed, offset=TWIN_OFFSET):
    """Links of a photo of a twin place: same keyframe pixels, 3D points moved by offset."""
    links = right_links(scene, n, seed)
    return Links(pixels=links.pixels, points=links.points + offset)


def random_links(n, seed):
    rng = np.random.default_rng(seed)
    pixels = np.column_stack([rng.uniform(0, 1920, n), rng.uniform(0, 1080, n)])
    points = np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-2, 2, n), rng.uniform(5, 15, n)])
    return Links(pixels=pixels, points=points)
