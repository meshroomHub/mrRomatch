import cv2
import numpy as np

from poseConsensus import Links, links_from_warp, solve_hypothesis, inlier_mask
from synthetic import K, make_scene, planar_points, project, camera_center, random_links


def identity_warp(w, h):
    warp = np.zeros((h, w, 3), dtype=np.float32)
    rows, cols = np.mgrid[0:h, 0:w]
    warp[..., 0] = cols / w
    warp[..., 1] = rows / h
    return warp


def test_links_from_identity_warp():
    warp = identity_warp(8, 8)
    conf = np.ones((8, 8), dtype=np.float32)
    obs = np.array([[1.2, 2.7], [5.0, 5.0], [7.9, 0.1]])
    pts = np.arange(9, dtype=np.float64).reshape(3, 3)
    links = links_from_warp(obs, pts, warp, conf, (8, 8), (8, 8), 0.1, None, None)
    assert len(links) == 3
    np.testing.assert_allclose(links.pixels, [[1, 2], [5, 5], [7, 0]])
    np.testing.assert_allclose(links.points, pts)


def test_links_drop_out_of_bounds():
    warp = identity_warp(8, 8)
    conf = np.ones((8, 8), dtype=np.float32)
    photo_mask = np.ones((8, 8), dtype=np.uint8)
    warp[3, 3, 0] = 1.2          # destination outside the keyframe
    conf[4, 4] = 0.01            # below min confidence
    photo_mask[5, 5] = 0         # masked in the photo
    obs = np.array([[8.0, 1.0], [3.5, 3.5], [4.5, 4.5], [5.5, 5.5]])
    pts = np.zeros((4, 3))
    links = links_from_warp(obs, pts, warp, conf, (8, 8), (8, 8), 0.1, photo_mask, None)
    assert len(links) == 0


def test_links_drop_masked_keyframe_destination():
    warp = identity_warp(8, 8)
    conf = np.ones((8, 8), dtype=np.float32)
    key_mask = np.ones((8, 8), dtype=np.uint8)
    key_mask[2, 1] = 0
    obs = np.array([[1.2, 2.7], [5.0, 5.0]])
    links = links_from_warp(obs, np.zeros((2, 3)), warp, conf, (8, 8), (8, 8), 0.1, None, key_mask)
    np.testing.assert_allclose(links.pixels, [[5, 5]])


def test_hypothesis_recovers_pose():
    scene = make_scene(0)
    rng = np.random.default_rng(1)
    pixels = project(K, scene["pose"], scene["points_a"])
    outliers = random_links(60, 2)
    links = Links(pixels=np.vstack([pixels, outliers.pixels]), points=np.vstack([scene["points_a"], outliers.points]))
    pose = solve_hypothesis(links, K, 4.0, 30)
    assert pose is not None
    np.testing.assert_allclose(camera_center(pose), camera_center(scene["pose"]), atol=1e-2)


def test_hypothesis_too_few_links():
    scene = make_scene(0)
    pixels = project(K, scene["pose"], scene["points_a"][:10])
    assert solve_hypothesis(Links(pixels=pixels, points=scene["points_a"][:10]), K, 4.0, 30) is None


def test_planar_scene_hypothesis():
    scene = make_scene(0)
    points = planar_points(0, 150)
    links = Links(pixels=project(K, scene["pose"], points), points=points)
    pose = solve_hypothesis(links, K, 4.0, 30)
    assert pose is not None
    np.testing.assert_allclose(camera_center(pose), camera_center(scene["pose"]), atol=1e-2)


def test_inlier_mask_rejects_behind_camera():
    scene = make_scene(0)
    pose = scene["pose"]
    R, _ = cv2.Rodrigues(pose.rvec)
    front = scene["points_a"][:1]
    x_cam = (R @ front.T).T + pose.tvec
    behind = (R.T @ (-x_cam - pose.tvec).T).T   # mirrored through the centre: same pixel, negative depth
    pixels = project(K, pose, front)
    links = Links(pixels=np.vstack([pixels, pixels]), points=np.vstack([front, behind]))
    np.testing.assert_array_equal(inlier_mask(pose, links, K, 1.0), [True, False])


# --- Task 3: photo vote, refinement and F ---

from poseConsensus import ConsensusParams, decide, fundamental
from synthetic import right_links, wrong_links, make_pose

PARAMS = ConsensusParams()


def test_decide_keeps_agreeing_photos():
    scene = make_scene(0)
    links = {1: right_links(scene, 100, 1), 2: right_links(scene, 100, 2), 3: right_links(scene, 100, 3),
             4: wrong_links(scene, 100, 4)}
    d = decide(links, K, PARAMS)
    assert d.status == "kept"
    assert d.kept == {1, 2, 3}
    np.testing.assert_allclose(camera_center(d.pose), camera_center(scene["pose"]), atol=1e-2)


def test_decide_rich_wrong_photo_does_not_win():
    scene = make_scene(0)
    links = {1: right_links(scene, 60, 1), 2: right_links(scene, 60, 2), 3: wrong_links(scene, 1000, 3)}
    d = decide(links, K, PARAMS)
    assert d.status == "kept"
    assert d.kept == {1, 2}


def test_decide_tie_between_groups_drops_all():
    scene = make_scene(0)
    links = {1: right_links(scene, 100, 1), 2: right_links(scene, 100, 2),
             3: wrong_links(scene, 100, 3), 4: wrong_links(scene, 100, 4)}
    d = decide(links, K, PARAMS)
    assert d.status == "no_winner"
    assert d.kept == set()


def test_decide_single_supporter_among_several_drops_all():
    scene = make_scene(0)
    links = {1: right_links(scene, 100, 1),
             2: wrong_links(scene, 100, 2, offset=np.array([100.0, 0.0, 0.0])),
             3: wrong_links(scene, 100, 3, offset=np.array([0.0, 100.0, 0.0]))}
    d = decide(links, K, PARAMS)
    assert d.status == "no_winner"
    assert d.kept == set()


def test_decide_inconclusive_photo_dropped():
    scene = make_scene(0)
    links = {1: right_links(scene, 100, 1), 2: right_links(scene, 100, 2), 3: right_links(scene, 5, 3)}
    d = decide(links, K, PARAMS)
    assert d.kept == {1, 2}
    assert d.inconclusive == {3}


def test_decide_single_candidate():
    scene = make_scene(0)
    d = decide({1: right_links(scene, 100, 1)}, K, PARAMS)
    assert d.status == "single"
    assert d.kept == {1}
    d = decide({1: random_links(100, 5)}, K, PARAMS)
    assert d.status in ("no_winner", "no_hypothesis")
    assert d.kept == set()


def test_decide_no_hypothesis():
    scene = make_scene(0)
    d = decide({1: right_links(scene, 5, 1), 2: right_links(scene, 5, 2)}, K, PARAMS)
    assert d.status == "no_hypothesis"
    assert d.kept == set()


def _epipolar_distances(F, x_ref, x_other):
    h_ref = np.column_stack([x_ref, np.ones(len(x_ref))])
    h_other = np.column_stack([x_other, np.ones(len(x_other))])
    lines = h_ref @ F.T
    return np.abs(np.sum(lines * h_other, axis=1)) / np.linalg.norm(lines[:, :2], axis=1)


def test_fundamental_orientation_both_ways():
    scene = make_scene(0)
    points = scene["points_a"][:20]
    K2 = np.array([[1500.0, 0.0, 1000.0], [0.0, 1500.0, 700.0], [0.0, 0.0, 1.0]])
    pose_a = scene["pose"]
    pose_b = make_pose([-0.1, 0.2, 0.05], [2.0, 0.5, -1.0])
    x_a = project(K, pose_a, points)
    x_b = project(K2, pose_b, points)
    Ra, _ = cv2.Rodrigues(pose_a.rvec)
    Rb, _ = cv2.Rodrigues(pose_b.rvec)
    F_ab = fundamental(K, Ra, pose_a.tvec, K2, Rb, pose_b.tvec)
    F_ba = fundamental(K2, Rb, pose_b.tvec, K, Ra, pose_a.tvec)
    assert np.all(_epipolar_distances(F_ab, x_a, x_b) < 1e-6)
    assert np.all(_epipolar_distances(F_ba, x_b, x_a) < 1e-6)
    assert np.any(_epipolar_distances(F_ab, x_b, x_a) > 1.0)


# --- Final review fixes ---

import poseConsensus


def test_decide_overlapping_groups_tie_drops_all():
    scene = make_scene(0)
    right_part = right_links(scene, 60, 6)
    twin_part = wrong_links(scene, 60, 7)
    both = Links(pixels=np.vstack([right_part.pixels, twin_part.pixels]),
                 points=np.vstack([right_part.points, twin_part.points]))
    links = {1: right_links(scene, 40, 1), 2: right_links(scene, 40, 2), 3: both,
             4: wrong_links(scene, 300, 4), 5: wrong_links(scene, 300, 5)}
    d = decide(links, K, PARAMS)
    assert d.status == "no_winner"
    assert d.kept == set()


def test_decide_rechecks_minimum_after_refinement(monkeypatch):
    scene = make_scene(0)
    far = make_pose([0.05, -0.1, 0.02], [50.0, 0.0, 0.0])
    monkeypatch.setattr(poseConsensus, "_refine", lambda pose, links, supporters, K, params: far)
    d = decide({1: right_links(scene, 100, 1), 2: right_links(scene, 100, 2)}, K, PARAMS)
    assert d.status == "no_winner"
    assert d.kept == set()


def test_decide_reports_hypotheses_without_winner():
    scene = make_scene(0)
    links = {1: right_links(scene, 100, 1), 2: right_links(scene, 100, 2),
             3: wrong_links(scene, 100, 3), 4: wrong_links(scene, 100, 4)}
    d = decide(links, K, PARAMS)
    assert d.status == "no_winner"
    assert d.winner is None
    assert d.hypotheses == {1: [1, 2], 2: [1, 2], 3: [3, 4], 4: [3, 4]}


def test_hypothesis_bunched_links_give_none():
    # All links within ~8 px: OpenCV's SQPnP raises on such a point set (seen on real data,
    # for a wrong photo whose RANSAC consensus was a small bunch). It must count as "no pose".
    scene = make_scene(0)
    rng = np.random.default_rng(3)
    cluster = scene["points_a"][0] + rng.normal(0, 0.01, (40, 3))
    links = Links(pixels=project(K, scene["pose"], cluster), points=cluster)
    assert solve_hypothesis(links, K, 8.0, 30) is None
