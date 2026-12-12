"""Regiony zájmu (ROI): léze, zdravá kost celé páteře, volitelně zdravá kost po obratlích.

Všechna pole jsou numpy v pořadí os (z, y, x), spacing_mm ve stejném pořadí.
"""
import numpy as np


def lesion_masks(lesion_labels, min_voxels=1):
    """Rozdělí masku lézí (každá léze má své ID) na {id: binární maska}."""
    out = {}
    for lesion_id in np.unique(lesion_labels):
        if lesion_id == 0:
            continue
        mask = lesion_labels == lesion_id
        if mask.sum() >= min_voxels:
            out[int(lesion_id)] = mask
    return out


def dilate(mask, spacing_mm, dilation_mm):
    """Zvětší masku o dilation_mm (elipsoid s poloměrem zaokrouhleným na celé voxely, SimpleITK)."""
    import SimpleITK as sitk

    if dilation_mm <= 0 or not mask.any():
        return mask.astype(bool)
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    img.SetSpacing(tuple(float(s) for s in reversed(spacing_mm)))
    radius = [max(1, round(dilation_mm / s)) for s in reversed(spacing_mm)]  # ve voxelech (x, y, z)
    return sitk.GetArrayFromImage(sitk.BinaryDilate(img, radius, sitk.sitkBall)) > 0


def healthy_bone(spine_labels, lesion_labels, spacing_mm, dilation_mm=3.0, exclude_labels=()):
    """Zdravá kost = obratle (bez vyřazených) minus léze zvětšené o dilation_mm."""
    bone = (spine_labels > 0) & ~np.isin(spine_labels, list(exclude_labels))
    return bone & ~dilate(lesion_labels > 0, spacing_mm, dilation_mm)


def healthy_bone_per_vertebra(spine_labels, lesion_labels, spacing_mm, dilation_mm=3.0, exclude_labels=()):
    """Zdravá kost každého obratle zvlášť: {číslo obratle z masky: binární maska}."""
    bone = healthy_bone(spine_labels, lesion_labels, spacing_mm, dilation_mm, exclude_labels)
    out = {}
    for label in np.unique(spine_labels[bone]):
        out[int(label)] = bone & (spine_labels == label)
    return out
