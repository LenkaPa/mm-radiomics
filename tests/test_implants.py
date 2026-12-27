import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "find_implants", Path(__file__).resolve().parents[1] / "scripts" / "find_implants.py")
find_implants = importlib.util.module_from_spec(spec)
spec.loader.exec_module(find_implants)


def test_bright_voxels_counted_per_vertebra():
    spine = np.zeros((4, 4, 4), dtype=np.uint16)
    spine[:2] = 20
    spine[2:] = 21
    image = np.full((4, 4, 4), 300, dtype=np.int16)
    image[3, 0, :3] = 3000
    assert find_implants.bright_voxels(image, spine, 2500) == {20: (32, 300.0, 0), 21: (32, 3000.0, 3)}
