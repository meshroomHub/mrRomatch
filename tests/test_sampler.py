import h5py
import numpy as np

from sampler import build_uncertainties


class _Info:
    width = 8
    height = 8


def _archives(tmp_path):
    fw = h5py.File(tmp_path / "warp.h5", "w")
    fc = h5py.File(tmp_path / "conf.h5", "w")
    fw.create_dataset("1_2", data=np.zeros((8, 8, 3), dtype=np.float16))
    fc.create_dataset("1_2", data=np.full((8, 8, 1), 255, dtype=np.uint8))
    return fw, fc


def test_empty_filters_without_filtering_keep_pairs(tmp_path):
    fw, fc = _archives(tmp_path)
    out = list(build_uncertainties({1: _Info(), 2: _Info()}, fw, fc, [(1, 2)], {}, 0.1))
    assert len(out) == 1


def test_empty_filters_with_filtering_drop_pairs(tmp_path):
    fw, fc = _archives(tmp_path)
    out = list(build_uncertainties({1: _Info(), 2: _Info()}, fw, fc, [(1, 2)], {}, 0.1, useFilters=True))
    assert out == []
