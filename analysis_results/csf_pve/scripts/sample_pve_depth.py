"""Resample FAST PVE to the DWI reference, then replay stored O3 column coordinates.

The DWI brain mask is deliberately not applied. Output has all template columns;
downstream analyses select their frozen node mask and order separately.
"""
import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform, map_coordinates

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "04_profile_sampling"))
from transform_t1_columns_to_dwi import load_dwi_geometry, load_transform_matrix

MANIFEST = REPO / "analysis_results/csf_pve/outputs/subject_manifest_327.csv"
PRIMARY = REPO / "analysis_results/csf_pve/primary_cn193_manifest.csv"
OUT = REPO / "analysis_results/csf_pve/outputs/depth_pve/primary_cn193"


def dwi_to_t1_voxel_matrix(t1_nu, registration, dwi_reference):
    """Map zero-based DWI voxel indices to zero-based conformed-T1 voxel indices."""
    t1 = nib.load(str(t1_nu))
    shape, t_mov = load_dwi_geometry(dwi_reference)
    reg = load_transform_matrix(registration)
    shift = np.eye(4)
    shift[:3, 3] = 1  # O3 transform outputs pipeline one-based DWI coordinates
    matrix = np.linalg.inv(t1.header.get_vox2ras_tkr()) @ np.linalg.inv(reg) @ t_mov @ shift
    assert matrix.shape == (4, 4) and np.isfinite(matrix).all()
    return matrix, shape


def resample_pve(pve, matrix, shape):
    data = np.asarray(nib.load(str(pve)).dataobj, dtype=np.float32)
    assert data.ndim == 3 and np.isfinite(data).all()
    assert data.min() >= -1e-5 and data.max() <= 1 + 1e-5
    return affine_transform(data, matrix[:3, :3], matrix[:3, 3],
                            output_shape=shape, order=1, mode="constant", cval=0,
                            prefilter=False, output=np.float32)


def sample_saved_columns(volume, profile_path):
    with np.load(profile_path) as z:
        coords = z["dwi_voxel_coordinates"].astype(float)
        mapping = z["mapping_valid"].astype(bool)
        analysis = z["in_analysis_mask"].astype(bool)
        vertex = z["fsaverage_vertex_id"].astype(int)
        fractions = z["depth_fractions"].astype(float)
        direction = str(z["depth_direction"].item())
        indexing = str(z["coordinate_indexing"].item())
    assert coords.ndim == 3 and coords.shape[1:] == (21, 3)
    assert direction == "pial_to_white"
    assert indexing == "0-based after subtracting 1 from transform output"
    assert np.allclose(fractions, np.arange(21)/20, atol=1e-7)
    assert np.array_equal(vertex, np.arange(len(vertex)))
    finite = np.isfinite(coords).all(axis=2)
    bounds = finite & ((coords >= 0) & (coords <= np.asarray(volume.shape)-1)).all(axis=2)
    sampled = np.full(coords.shape[:2], np.nan, np.float32)
    keep = bounds & mapping[:, None] & analysis[:, None]
    if keep.any():
        sampled[keep] = map_coordinates(volume, coords[keep].T, order=1,
                                        mode="nearest", prefilter=False)
    return sampled, keep, vertex


def run_subject(row):
    sid = row.subject_id
    primary = pd.read_csv(PRIMARY)
    if sid not in set(primary.subject_id):
        raise ValueError(f"{sid}: outside frozen 193-CN main-analysis cohort")
    if not bool(row.input_complete) or not bool(row.in_valid325):
        raise ValueError(f"{sid}: incomplete or outside valid325")
    pve_dir = REPO / "analysis_results/csf_pve/outputs/subjects" / sid
    paths = [pve_dir / f"{sid}_pve_{k}.nii.gz" for k in range(3)]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    matrix, shape = dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path),
                                           Path(row.md_image))
    output = OUT / sid
    output.mkdir(parents=True, exist_ok=True)
    volumes = [resample_pve(path, matrix, shape) for path in paths]
    total = sum(volumes)
    supported = total > .95
    partial_support = (total > 1e-4) & ~supported
    assert np.isfinite(total).all() and supported.any()
    assert np.max(np.abs(total[supported]-1)) < .05
    summary = {"subject_id": sid, "dwi_shape": shape, "sampling_order": 1,
               "cohort": "primary_cn193", "cohort_n": 193,
               "cohort_order": int(primary.set_index("subject_id").loc[sid, "cohort_order"]),
               "dwi_brain_mask_applied": False, "pve_order": ["CSF", "GM", "WM"],
               "depth_direction": "pial_to_white", "dwi_to_t1_voxel": matrix.tolist(),
               "n_supported_dwi_voxels": int(supported.sum()),
               "n_partial_T1_support_voxels": int(partial_support.sum()),
               "partial_T1_support_note": "No renormalization; zeros outside T1 extraction are structural"}
    for hemi in ("lh", "rh"):
        sampled = []
        masks = []
        vertex0 = None
        for volume in volumes:
            values, keep, vertex = sample_saved_columns(volume, Path(getattr(row, f"profile_{hemi}")))
            sampled.append(values)
            masks.append(keep)
            if vertex0 is None:
                vertex0 = vertex
            else:
                assert np.array_equal(vertex0, vertex)
        assert all(np.array_equal(masks[0], x) for x in masks[1:])
        stack = np.stack(sampled, axis=-1)
        assert stack.shape == (len(vertex0), 21, 3)
        finite = np.isfinite(stack).all(axis=-1)
        assert np.nanmin(stack) >= -1e-5 and np.nanmax(stack) <= 1+1e-5
        np.savez_compressed(output / f"{sid}_{hemi}_pve_depth.npz", pve=stack,
                            valid_geometry=masks[0], fsaverage_vertex_id=vertex0,
                            depth_fractions=np.arange(21)/20)
        summary[f"{hemi}_shape"] = list(stack.shape)
        summary[f"{hemi}_finite_samples"] = int(finite.sum())
    (output / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    row = pd.read_csv(MANIFEST).iloc[args.index]
    run_subject(row)
