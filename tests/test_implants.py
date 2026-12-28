import numpy as np
import pytest

pytest.importorskip("SimpleITK")

from mmrad import implants  # noqa: E402


def spine_with_bone(labels=(20, 21, 22, 23, 24)):
    """Vertebrae stacked along z (10 slices each, y < 10) with free space behind them (y >= 10)."""
    spine = np.zeros((10 * len(labels), 20, 20), np.uint16)
    for i, label in enumerate(labels):
        spine[10 * i:10 * (i + 1), :10] = label
    return np.full(spine.shape, 400, np.int16), spine


def test_no_metal():
    image, spine = spine_with_bone()
    assert implants.find_metal_vertebrae(image, spine, 1000, 5) == ({}, [])


def test_vertebra_bridged_by_rod_is_excluded():
    image, spine = spine_with_bone()
    image[5, 2:14, 5] = 2000        # screw in 20
    image[25, 2:14, 5] = 2000       # screw in 22
    image[5:26, 13, 5] = 2000       # rod behind the spine, does not touch 21
    touched, excluded = implants.find_metal_vertebrae(image, spine, 1000, 5)
    assert touched == {20: 8, 22: 8}
    assert excluded == [20, 21, 22]


def test_darker_rod_still_joins_screws():
    image, spine = spine_with_bone()
    image[5, 2:14, 5] = image[25, 2:14, 5] = 2000
    image[6:25, 13, 5] = 800        # thin rod below the metal threshold
    assert implants.find_metal_vertebrae(image, spine, 1000, 5)[1] == [20, 22]
    assert implants.find_metal_vertebrae(image, spine, 1000, 5, join_threshold=700)[1] == [20, 21, 22]


def test_separate_implants_do_not_exclude_vertebrae_between():
    image, spine = spine_with_bone()
    image[5, 2:14, 5] = 2000
    image[45, 2:14, 5] = 2000
    assert implants.find_metal_vertebrae(image, spine, 1000, 5)[1] == [20, 24]


def test_order_by_position_not_by_label():
    image, spine = spine_with_bone(labels=(7, 28, 8))
    image[5:26, 5, 5] = 2000
    image[10:20, 5, 5] = 400
    image[5, 5:14, 5] = image[25, 5:14, 5] = image[5:26, 13, 5] = 2000
    assert implants.find_metal_vertebrae(image, spine, 1000, 5)[1] == [7, 8, 28]


def test_few_bright_voxels_ignored():
    image, spine = spine_with_bone()
    image[5, 5, 5:9] = 2000
    assert implants.find_metal_vertebrae(image, spine, 1000, 5)[1] == []


def test_defaults_used_without_config_section():
    assert implants.settings({}) == implants.DEFAULTS


def test_table_with_other_settings_is_not_reused(tmp_path):
    (tmp_path / "implants.csv").write_text(
        "exam,reconstruction,threshold,min_voxels,status,excluded_vertebrae\nA,CaSupp100,1000,5,implant,20\n")
    assert implants.read_table({"paths": {"output": str(tmp_path)}}) == {}
