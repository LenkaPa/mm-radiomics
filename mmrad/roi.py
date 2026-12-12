"""Regions of interest: lesions, healthy bone of the whole spine, optionally healthy bone per vertebra.

All arrays are numpy arrays with axes (z, y, x); spacing_mm uses the same order.
"""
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
