import json

import cv2
import h5py
import numpy as np
import pytest

from poseConsensus import ConsensusParams, Links
from poseFilter import filter_keyframe, compute_pose_filter
from synthetic import K, make_scene, make_pose, right_links, wrong_links

KEY = 1
PHOTO_SIZE = (320, 240)
KEY_SIZE = (1920, 1080)
K_PHOTO = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]])


def _photo_cams(ids):
    cams = {}
    for i, pid in enumerate(ids):
        pose = make_pose([0.0, 0.1 * i, 0.0], [1.0 + i, 0.5, -1.0])
        R, _ = cv2.Rodrigues(pose.rvec)
        cams[pid] = (K_PHOTO, R, pose.tvec)
    return cams


def _entries(pairs, threshold=4.0):
    return {pair: {"model": [0.0] * 9, "threshold": threshold} for pair in pairs}


def _epipolar_ok(entry, x_ref, x_other, tol):
    F = np.array(entry["model"]).reshape(3, 3)
    line = F @ np.array([x_ref[0], x_ref[1], 1.0])
    return abs(line @ np.array([x_other[0], x_other[1], 1.0])) / np.linalg.norm(line[:2]) < tol


def test_filter_keyframe_writes_kept_pairs_only():
    scene = make_scene(0)
    links = {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2), 12: wrong_links(scene, 100, 3)}
    cams = _photo_cams([10, 11, 12])
    entries, report = filter_keyframe(KEY, _entries([(KEY, 10), (11, KEY), (KEY, 12)]), links, K, cams,
                                      ConsensusParams(), 0.0)
    assert set(entries) == {(KEY, 10), (11, KEY)}
    assert report["status"] == "kept"
    assert report["kept"] == [10, 11]
    assert report["dropped"] == [12]
    point = scene["points_a"][0]
    x_key = cv2.projectPoints(point[None], scene["pose"].rvec, scene["pose"].tvec, K, None)[0].ravel()
    for pid, pair, key_is_ref in ((10, (KEY, 10), True), (11, (11, KEY), False)):
        Kp, R, t = cams[pid]
        x_photo = cv2.projectPoints(point[None], cv2.Rodrigues(R)[0], t, Kp, None)[0].ravel()
        if key_is_ref:
            assert _epipolar_ok(entries[pair], x_key, x_photo, 1.0)
        else:
            assert _epipolar_ok(entries[pair], x_photo, x_key, 1.0)


def test_filter_keyframe_threshold_fallback():
    scene = make_scene(0)
    links = {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2)}
    cams = _photo_cams([10, 11])
    pairs = _entries([(KEY, 10), (KEY, 11)], threshold=4.0)
    entries, _ = filter_keyframe(KEY, pairs, links, K, cams, ConsensusParams(), 0.0)
    assert {e["threshold"] for e in entries.values()} == {4.0}
    entries, _ = filter_keyframe(KEY, pairs, links, K, cams, ConsensusParams(), 3.5)
    assert {e["threshold"] for e in entries.values()} == {3.5}


# --- compute_pose_filter on small real files ---

def _intrinsic_json(iid, size, K_, k1=None):
    w, h = size
    disto = {} if k1 is None else {"distortionType": "radialk3", "distortionParams": [str(k1), "0", "0"],
                                   "distortionLocked": "false"}
    return {"intrinsicId": str(iid), "width": str(w), "height": str(h), "sensorWidth": "36", "sensorHeight": "24",
            "serialNumber": "", "type": "pinhole", "initializationMode": "none", "initialFocalLength": "-1",
            "focalLength": str(K_[0, 0] * 36.0 / w), "pixelRatio": "1", "pixelRatioLocked": "true",
            "offsetLocked": "false", "scaleLocked": "false",
            "principalPoint": [str(K_[0, 2] - w / 2), str(K_[1, 2] - h / 2)],
            "distortionInitializationMode": "none", "distortionParams": "", "undistortionOffset": ["0", "0"],
            "undistortionParams": "", "distortionType": "none", "undistortionType": "none", "locked": "false",
            **disto}


def _view_json(vid, iid, pid, size, path):
    return {"viewId": str(vid), "poseId": str(pid), "frameId": str(vid), "intrinsicId": str(iid),
            "path": path, "width": str(size[0]), "height": str(size[1])}


def _write_sfm(path, views, intrinsics, poses, structure):
    data = {"version": ["1", "2", "14"], "views": views, "intrinsics": intrinsics, "poses": poses}
    if structure:
        data["structure"] = structure
    path.write_text(json.dumps(data))
    return str(path)


def _dataset(tmp_path, photo_links, key_intrinsic=True, store_opposite=True, extra_pairs=(), key_k1=None):
    """Write input/reference SfMData, warp/confidence archives and filters for one keyframe."""
    rng = np.random.default_rng(0)
    pids = sorted(photo_links)
    cams = _photo_cams(pids)
    key_view = _view_json(KEY, 1 if key_intrinsic else 4294967295, KEY, KEY_SIZE, str(tmp_path / "key.jpg"))
    photo_views = [_view_json(pid, 2, pid, PHOTO_SIZE, str(tmp_path / f"p{pid}.jpg")) for pid in pids]
    intrinsics = [_intrinsic_json(2, PHOTO_SIZE, K_PHOTO)]
    poses = []
    for pid in pids:
        _, R, t = cams[pid]
        C = -R.T @ t
        poses.append({"poseId": str(pid), "pose": {"transform": {"rotation": [str(v) for v in R.ravel()],
                      "center": [str(v) for v in C]}, "locked": "false"}})
    structure = []
    warp_h, warp_w = PHOTO_SIZE[1], PHOTO_SIZE[0]
    with h5py.File(tmp_path / "warp.h5", "w") as fw, h5py.File(tmp_path / "conf.h5", "w") as fc:
        for pid in pids:
            links = photo_links[pid]
            warp = np.zeros((warp_h, warp_w, 3), dtype=np.float32)
            conf = np.zeros((warp_h, warp_w, 1), dtype=np.uint8)
            cells = rng.choice(warp_h * warp_w, len(links), replace=False)
            for i, cell in enumerate(cells):
                row, col = divmod(int(cell), warp_w)
                warp[row, col, 0] = links.pixels[i, 0] / KEY_SIZE[0]
                warp[row, col, 1] = links.pixels[i, 1] / KEY_SIZE[1]
                conf[row, col, 0] = 255
                structure.append({"landmarkId": str(len(structure)), "descType": "sift",
                                  "color": ["255", "255", "255"], "X": [str(v) for v in links.points[i]],
                                  "observations": [{"observationId": str(pid), "featureId": str(i),
                                                    "x": [str(col + 0.5), str(row + 0.5)], "scale": "1"}]})
            key = f"{pid}_{KEY}" if store_opposite else f"{KEY}_{pid}"
            fw.create_dataset(key, data=warp.astype(np.float16))
            fc.create_dataset(key, data=conf)
    all_intrinsics = intrinsics + ([_intrinsic_json(1, KEY_SIZE, K, key_k1)] if key_intrinsic else [])
    inp = _write_sfm(tmp_path / "input.sfm", [key_view] + photo_views, all_intrinsics, [], [])
    ref = _write_sfm(tmp_path / "reference.sfm", photo_views, intrinsics, poses, structure)
    filters = tmp_path / "filters"
    filters.mkdir()
    entries = [[[KEY, pid], {"model": [0.0] * 9, "threshold": 4.0}] for pid in pids]
    entries += [[list(pair), {"model": [1.0] * 9, "threshold": 2.0}] for pair in extra_pairs]
    (filters / "matches_0.json").write_text(json.dumps(entries))
    out = tmp_path / "out"
    out.mkdir()
    return dict(inputSfMData=inp, referenceSfMData=ref, warpArchive=str(tmp_path / "warp.h5"),
                confidenceArchive=str(tmp_path / "conf.h5"), filtersFolder=str(filters), masksFolders=[],
                masksExtension="exr", outputFolder=str(out), minConfidence=0.1, reprojectionThreshold=8.0,
                minLinksPerHypothesis=30, minSupportInliers=15, minSupportRatio=0.3, minSupportingPhotos=2,
                epipolarThreshold=0.0)


def _read(out, chunk, name="matches"):
    return json.loads((out / f"{name}_{chunk}.json").read_text())


def test_compute_keeps_right_photos(tmp_path):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2),
                               12: wrong_links(scene, 100, 3)})
    compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=1)
    out = tmp_path / "out"
    assert sorted(tuple(e[0]) for e in _read(out, 0)) == [(KEY, 10), (KEY, 11)]
    assert _read(out, 0, "report")[str(KEY)]["status"] == "kept"


def test_missing_opposite_warps_raises(tmp_path):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2)},
                    store_opposite=False)
    with pytest.raises(RuntimeError, match="Store Opposite Direction"):
        compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=1)


def test_keyframe_without_intrinsic_dropped(tmp_path):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2)},
                    key_intrinsic=False)
    compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=1)
    out = tmp_path / "out"
    assert _read(out, 0) == []
    assert _read(out, 0, "report")[str(KEY)]["status"] == "no_intrinsic"


def test_passthrough_pairs_copied_by_chunk_zero(tmp_path):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2)},
                    extra_pairs=[(10, 11)])
    compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=2)
    compute_pose_filter(**args, rangeIteration=1, rangeBlocksCount=2)
    out = tmp_path / "out"
    passthrough = [e for e in _read(out, 0) if tuple(e[0]) == (10, 11)]
    assert passthrough == [[[10, 11], {"model": [1.0] * 9, "threshold": 2.0}]]
    assert not any(tuple(e[0]) == (10, 11) for e in _read(out, 1))


def test_report_lists_hypotheses(tmp_path):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2),
                               12: wrong_links(scene, 100, 3), 13: wrong_links(scene, 100, 4)})
    compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=1)
    report = _read(tmp_path / "out", 0, "report")[str(KEY)]
    assert report["status"] == "no_winner"
    assert report["winner"] is None
    assert report["hypotheses"] == {"10": [10, 11], "11": [10, 11], "12": [12, 13], "13": [12, 13]}


def test_warns_when_distortion_exceeds_threshold(tmp_path, caplog):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2)}, key_k1=-0.1)
    with caplog.at_level("WARNING"):
        compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=1)
    assert any("distortion" in r.getMessage() for r in caplog.records)


def test_no_distortion_warning_without_distortion(tmp_path, caplog):
    scene = make_scene(0)
    args = _dataset(tmp_path, {10: right_links(scene, 100, 1), 11: right_links(scene, 100, 2)})
    with caplog.at_level("WARNING"):
        compute_pose_filter(**args, rangeIteration=0, rangeBlocksCount=1)
    assert not any("distortion" in r.getMessage() for r in caplog.records)
