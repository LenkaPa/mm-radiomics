"""Regions of interest: lesions, healthy bone of the whole spine, optionally healthy bone per vertebra.

All arrays are numpy arrays with axes (z, y, x); spacing_mm uses the same order.
"""
import re

import numpy as np


def lesion_masks(lesion_labels, min_voxels=1):
    """Split a labelled lesion mask (one ID per lesion) into {ID: binary mask}."""
    out = {}
    for lesion_id in np.unique(lesion_labels):
        if lesion_id == 0:
            continue
        mask = lesion_labels == lesion_id
        if mask.sum() >= min_voxels:
            out[int(lesion_id)] = mask
    return out


def dilate(mask, spacing_mm, dilation_mm):
    """Grow a binary mask by dilation_mm (ball kernel with radius rounded to whole voxels, SimpleITK)."""
    import SimpleITK as sitk

    if dilation_mm <= 0 or not mask.any():
        return mask.astype(bool)
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    img.SetSpacing(tuple(float(s) for s in reversed(spacing_mm)))
    radius = [max(1, round(dilation_mm / s)) for s in reversed(spacing_mm)]  # in voxels (x, y, z)
    return sitk.GetArrayFromImage(sitk.BinaryDilate(img, radius, sitk.sitkBall)) > 0


def healthy_bone(spine_labels, lesion_labels, spacing_mm, dilation_mm=3.0, exclude_labels=()):
    """Healthy bone = vertebrae (without excluded ones) minus lesions grown by dilation_mm."""
    bone = (spine_labels > 0) & ~np.isin(spine_labels, list(exclude_labels))
    return bone & ~dilate(lesion_labels > 0, spacing_mm, dilation_mm)


def healthy_bone_per_vertebra(spine_labels, lesion_labels, spacing_mm, dilation_mm=3.0, exclude_labels=()):
    """Healthy bone of each vertebra separately: {vertebra label from the mask: binary mask}."""
    bone = healthy_bone(spine_labels, lesion_labels, spacing_mm, dilation_mm, exclude_labels)
    out = {}
    for label in np.unique(spine_labels[bone]):
        out[int(label)] = bone & (spine_labels == label)
    return out


def erode_voxels(mask, voxels=1):
    """Shrink a binary mask by a number of voxels (ball kernel on the voxel grid, SimpleITK)."""
    import SimpleITK as sitk

    if voxels <= 0 or not mask.any():
        return mask.astype(bool)
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    return sitk.GetArrayFromImage(sitk.BinaryErode(img, [voxels] * 3, sitk.sitkBall)) > 0


def dilate_voxels(mask, voxels=1):
    """Grow a binary mask by a number of voxels (ball kernel on the voxel grid, SimpleITK)."""
    import SimpleITK as sitk

    if voxels <= 0 or not mask.any():
        return mask.astype(bool)
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    return sitk.GetArrayFromImage(sitk.BinaryDilate(img, [voxels] * 3, sitk.sitkBall)) > 0


_MASK_PERTURBATION = re.compile(r"^(erode|dilate)_(\d+)voxels?$")


def parse_mask_perturbation(name):
    """'erode_1voxel' -> ('erode', 1), 'dilate_2voxels' -> ('dilate', 2); ValueError for other names."""
    match = _MASK_PERTURBATION.match(name)
    if not match:
        raise ValueError(f"Unknown mask perturbation '{name}', use e.g. erode_1voxel or dilate_1voxel.")
    return match.group(1), int(match.group(2))


def perturb_mask(mask, name):
    """Apply a mask perturbation given by its name from config.yaml (e.g. erode_1voxel)."""
    operation, voxels = parse_mask_perturbation(name)
    return erode_voxels(mask, voxels) if operation == "erode" else dilate_voxels(mask, voxels)
