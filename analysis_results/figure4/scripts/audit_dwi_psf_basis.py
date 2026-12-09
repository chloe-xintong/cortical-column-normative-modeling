#!/usr/bin/env python3
"""Audit DWI acquisition geometry and estimate residual-field smoothness.

The script has three independent subcommands:

``acquisition`` summarizes raw DWI sidecars and NIfTI geometry for the Figure 4
cohort; ``simulate`` validates the Gaussian ACF estimator; and ``empirical``
selects a fixed random sample, refits tensors with MRtrix ``dwi2tensor``, and
estimates residual smoothness in the brain and rasterized O3 cortical mask.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

FWHM_TO_SIGMA = 2.354820045
DEFAULT_SEED = 20261125


def inventory_by_subject(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype={"subject": str})
    if table.subject.duplicated().any():
        raise ValueError("Inventory contains duplicate subjects")
    return table.set_index("subject", drop=False)


def json_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


def acquisition(args: argparse.Namespace) -> None:
    cohort = pd.read_csv(args.manifest, dtype={"subject_id": str})
    inventory = inventory_by_subject(args.inventory)
    rows: list[dict[str, object]] = []
    sidecar_fields = (
        "AcquisitionMatrixPE", "ReconMatrixPE", "AcquisitionMatrix",
        "ReconMatrix", "PartialFourier", "PartialFourierDirection",
        "PhaseEncodingDirection", "TotalReadoutTime", "ParallelReductionFactorInPlane",
        "MultibandAccelerationFactor", "Manufacturer", "ManufacturersModelName",
        "MagneticFieldStrength", "PulseSequenceDetails", "ProtocolName",
        "SeriesDescription",
    )
    for subject_id in cohort.subject_id:
        if subject_id not in inventory.index:
            raise FileNotFoundError(f"No inventory row for {subject_id}")
        item = inventory.loc[subject_id]
        sidecar_path = Path(item.dwi_json_path)
        image_path = Path(item.dwi_path)
        sidecar = json.loads(sidecar_path.read_text())
        image = nib.load(str(image_path))
        row: dict[str, object] = {
            "subject_id": subject_id,
            "dwi_json": str(sidecar_path), "dwi_image": str(image_path),
            "matrix_x": image.shape[0], "matrix_y": image.shape[1],
            "matrix_z": image.shape[2], "n_volumes": image.shape[3],
            "voxel_x_mm": round(float(image.header.get_zooms()[0]), 6),
            "voxel_y_mm": round(float(image.header.get_zooms()[1]), 6),
            "voxel_z_mm": round(float(image.header.get_zooms()[2]), 6),
        }
        row.update({field: json_value(sidecar.get(field)) for field in sidecar_fields})
        rows.append(row)
    detail = pd.DataFrame(rows)
    protocol_columns = [
        "AcquisitionMatrixPE", "ReconMatrixPE", "AcquisitionMatrix", "ReconMatrix",
        "matrix_x", "matrix_y", "matrix_z", "n_volumes", "voxel_x_mm",
        "voxel_y_mm", "voxel_z_mm", "PartialFourier", "PartialFourierDirection",
        "PhaseEncodingDirection", "ParallelReductionFactorInPlane",
        "MultibandAccelerationFactor", "Manufacturer", "ManufacturersModelName",
        "MagneticFieldStrength", "ProtocolName", "SeriesDescription",
    ]
    normalized = detail.copy()
    for column in protocol_columns:
        normalized[column] = normalized[column].fillna("").astype(str)
    keys = normalized[protocol_columns].agg("|".join, axis=1)
    labels = {key: f"protocol_{index + 1:02d}" for index, key in enumerate(sorted(keys.unique()))}
    detail.insert(1, "protocol_id", keys.map(labels))
    summary = (
        detail.groupby("protocol_id", observed=True)
        .agg(n_subjects=("subject_id", "size"), subject_ids=("subject_id", lambda x: ";".join(x)))
        .reset_index()
        .merge(detail.drop_duplicates("protocol_id")[["protocol_id", *protocol_columns]], on="protocol_id")
        .sort_values(["n_subjects", "protocol_id"], ascending=[False, True])
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.output_dir / "dwi_acquisition_parameters_by_subject.csv", index=False)
    summary.to_csv(args.output_dir / "dwi_acquisition_protocols.csv", index=False)
    report = {
        "n_subjects": len(detail), "n_protocols": len(summary),
        "missing_by_field": {column: int(detail[column].eq("").sum()) for column in sidecar_fields},
        "manifest": str(args.manifest), "inventory": str(args.inventory),
    }
    (args.output_dir / "dwi_acquisition_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def lag_correlations(field: np.ndarray, mask: np.ndarray, voxel_sizes: np.ndarray) -> pd.DataFrame:
    """Pool within-volume centered cross-products for axis-aligned lags."""
    if field.ndim == 3:
        field = field[..., None]
    rows = []
    for axis in range(3):
        for lag in (1, 2, 3):
            left = [slice(None)] * 3
            right = [slice(None)] * 3
            left[axis] = slice(None, -lag)
            right[axis] = slice(lag, None)
            pair_mask = mask[tuple(left)] & mask[tuple(right)]
            a = np.asarray(field[tuple(left)], dtype=np.float64)[pair_mask]
            b = np.asarray(field[tuple(right)], dtype=np.float64)[pair_mask]
            if a.ndim == 1:
                a, b = a[:, None], b[:, None]
            finite = np.isfinite(a) & np.isfinite(b)
            count = int(finite.sum())
            if count < 100:
                rho = np.nan
            else:
                a = np.where(finite, a, np.nan)
                b = np.where(finite, b, np.nan)
                a -= np.nanmean(a, axis=0, keepdims=True)
                b -= np.nanmean(b, axis=0, keepdims=True)
                numerator = np.nansum(a * b)
                denominator = math.sqrt(np.nansum(a * a) * np.nansum(b * b))
                rho = numerator / denominator if denominator > 0 else np.nan
            rows.append({"axis": axis, "lag_voxels": lag,
                         "distance_mm": lag * voxel_sizes[axis],
                         "correlation": rho, "n_pairs_times_volumes": count})
    return pd.DataFrame(rows)


def fit_gaussian_psf(acf: pd.DataFrame) -> dict[str, float | int]:
    """Fit rho(d)=exp[-d^2/(4 sigma_psf^2)] through the origin in log space."""
    lag_one = acf.loc[acf.lag_voxels.eq(1), "correlation"].to_numpy(float)
    # Treat correlations below 0.02 at the shortest sampled separation as
    # unresolved/white. This prevents fitting chance-positive long-lag ACFs;
    # it also makes the resolution limit explicit for native 2-mm data.
    if not np.isfinite(lag_one).any() or float(np.nanmedian(lag_one)) < 0.02:
        return {"effective_psf_fwhm_mm": 0.0, "acf_fit_r2": np.nan,
                "n_acf_points": 0}
    valid = acf.correlation.between(1e-6, 0.999999) & np.isfinite(acf.correlation)
    fit = acf.loc[valid]
    if len(fit) < 2:
        return {"effective_psf_fwhm_mm": 0.0, "acf_fit_r2": np.nan,
                "n_acf_points": len(fit)}
    x = np.square(fit.distance_mm.to_numpy(float))
    y = np.log(fit.correlation.to_numpy(float))
    weights = np.sqrt(fit.n_pairs_times_volumes.to_numpy(float))
    slope = float(np.sum(weights * x * y) / np.sum(weights * x * x))
    if slope >= 0:
        fwhm = 0.0
        predicted = np.zeros_like(y)
    else:
        fwhm = FWHM_TO_SIGMA * math.sqrt(-1.0 / (4.0 * slope))
        predicted = slope * x
    ss_res = float(np.sum(weights * np.square(y - predicted)))
    mean = float(np.average(y, weights=weights))
    ss_tot = float(np.sum(weights * np.square(y - mean)))
    return {"effective_psf_fwhm_mm": fwhm,
            "acf_fit_r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
            "n_acf_points": len(fit)}


def simulate(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    shape = tuple(args.shape)
    voxel_sizes = np.asarray(args.voxel_sizes, dtype=float)
    mask = np.ones(shape, dtype=bool)
    mask[:4] = mask[-4:] = False
    mask[:, :4] = mask[:, -4:] = False
    mask[:, :, :4] = mask[:, :, -4:] = False
    rows, acf_rows = [], []
    for truth in (0.0, 1.0, 2.0, 3.0):
        estimates = []
        for realization in range(args.realizations):
            field = rng.standard_normal(shape)
            if truth > 0:
                field = gaussian_filter(field, truth / FWHM_TO_SIGMA / voxel_sizes,
                                        mode="constant", truncate=4.0)
            acf = lag_correlations(field, mask, voxel_sizes)
            estimate = fit_gaussian_psf(acf)
            estimates.append(float(estimate["effective_psf_fwhm_mm"]))
            acf_rows.append(acf.assign(true_fwhm_mm=truth, realization=realization))
        values = np.asarray(estimates)
        rows.append({"true_fwhm_mm": truth, "n_realizations": len(values),
                     "estimated_median_mm": np.median(values),
                     "estimated_q25_mm": np.quantile(values, .25),
                     "estimated_q75_mm": np.quantile(values, .75),
                     "bias_median_mm": np.median(values) - truth,
                     "rmse_mm": np.sqrt(np.mean(np.square(values - truth)))})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "acf_estimator_simulation_summary.csv", index=False)
    pd.concat(acf_rows, ignore_index=True).to_csv(args.output_dir / "acf_estimator_simulation_acf.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def cortical_mask(row: pd.Series, shape: tuple[int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for hemisphere in ("lh", "rh"):
        with np.load(row[f"clean_profile_{hemisphere}"], allow_pickle=True) as data:
            coordinates = np.asarray(data["dwi_voxel_coordinates"], dtype=float)
            valid = np.asarray(data["coordinate_in_bounds_mask"], dtype=bool).all(axis=1)
            valid &= np.asarray(data["mapping_valid"], dtype=bool)
            if "in_analysis_mask" in data.files:
                valid &= np.asarray(data["in_analysis_mask"], dtype=bool)
            if "column_valid" in data.files:
                valid &= np.asarray(data["column_valid"], dtype=bool)
            indices = np.rint(coordinates[valid].reshape(-1, 3)).astype(int)
            inside = np.all((indices >= 0) & (indices < np.asarray(shape)), axis=1)
            indices = indices[inside]
            mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return mask


def empirical(args: argparse.Namespace) -> None:
    cohort = pd.read_csv(args.manifest, dtype={"subject_id": str})
    inventory = inventory_by_subject(args.inventory)
    rng = np.random.default_rng(args.seed)
    selected_ids = sorted(rng.choice(cohort.subject_id.to_numpy(), size=args.n_subjects,
                                     replace=False).tolist())
    selected = cohort.set_index("subject_id").loc[selected_ids].reset_index()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected[["subject_id"]].assign(selection_seed=args.seed).to_csv(
        args.output_dir / "empirical_fwhm_selected_subjects.csv", index=False)
    if args.selection_index is not None:
        selected = selected.iloc[[args.selection_index]].copy()
    estimates, acf_all = [], []
    for number, row in selected.iterrows():
        subject_id = row.subject_id
        source = Path(row.md_image).parent / f"{subject_id}_05_biascorrected.mif"
        brain_path = Path(row.md_image).parent / f"{subject_id}_corrected_mean_b0_brain_mask.nii.gz"
        if not source.is_file() or not brain_path.is_file():
            raise FileNotFoundError(f"Missing processed DWI or mask for {subject_id}")
        with tempfile.TemporaryDirectory(prefix=f"f4psf_{subject_id}_") as temporary:
            temporary = Path(temporary)
            tensor = temporary / "tensor.mif"
            predicted = temporary / "predicted.mif"
            residual = temporary / "residual.nii.gz"
            subprocess.run([args.dwi2tensor, str(source), str(tensor), "-mask", str(brain_path),
                            "-predicted_signal", str(predicted), "-nthreads", str(args.threads),
                            "-quiet"], check=True)
            subprocess.run([args.mrcalc, str(source), str(predicted), "-subtract", str(residual),
                            "-force", "-quiet"], check=True)
            image = nib.load(str(residual))
            data = np.asanyarray(image.dataobj, dtype=np.float32)
            voxel_sizes = np.asarray(image.header.get_zooms()[:3], dtype=float)
            brain = np.asanyarray(nib.load(str(brain_path)).dataobj) > 0
            masks = {"brain": brain, "gray_matter_o3_rasterized": cortical_mask(row, data.shape[:3]) & brain}
            for mask_name, mask in masks.items():
                acf = lag_correlations(data, mask, voxel_sizes)
                fit = fit_gaussian_psf(acf)
                estimates.append({"subject_id": subject_id, "mask": mask_name,
                                  "n_mask_voxels": int(mask.sum()), **fit})
                acf_all.append(acf.assign(subject_id=subject_id, mask=mask_name))
        print(f"[{number + 1}/{len(selected)}] {subject_id}", flush=True)
    result = pd.DataFrame(estimates)
    if args.selection_index is not None:
        subject_dir = args.output_dir / "subjects" / str(selected.iloc[0].subject_id)
        subject_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(subject_dir / "empirical_residual_fwhm.csv", index=False)
        pd.concat(acf_all, ignore_index=True).to_csv(subject_dir / "empirical_residual_acf.csv", index=False)
        return
    result.to_csv(args.output_dir / "empirical_residual_fwhm_by_subject.csv", index=False)
    pd.concat(acf_all, ignore_index=True).to_csv(args.output_dir / "empirical_residual_acf_by_subject.csv", index=False)
    summary = result.groupby("mask").effective_psf_fwhm_mm.agg(
        n_subjects="count", median_mm="median", q25_mm=lambda x: x.quantile(.25),
        q75_mm=lambda x: x.quantile(.75), minimum_mm="min", maximum_mm="max").reset_index()
    summary.to_csv(args.output_dir / "empirical_residual_fwhm_summary.csv", index=False)
    print(summary.to_string(index=False))


def aggregate_empirical(args: argparse.Namespace) -> None:
    selection = pd.read_csv(args.output_dir / "empirical_fwhm_selected_subjects.csv",
                            dtype={"subject_id": str})
    estimates, acfs, missing = [], [], []
    for subject_id in selection.subject_id:
        root = args.output_dir / "subjects" / subject_id
        estimate = root / "empirical_residual_fwhm.csv"
        acf = root / "empirical_residual_acf.csv"
        if not estimate.is_file() or not acf.is_file():
            missing.append(subject_id)
            continue
        estimates.append(pd.read_csv(estimate, dtype={"subject_id": str}))
        acfs.append(pd.read_csv(acf, dtype={"subject_id": str}))
    if missing:
        raise RuntimeError(f"Missing empirical outputs for {len(missing)} subjects: {missing}")
    result = pd.concat(estimates, ignore_index=True)
    result.to_csv(args.output_dir / "empirical_residual_fwhm_by_subject.csv", index=False)
    pd.concat(acfs, ignore_index=True).to_csv(args.output_dir / "empirical_residual_acf_by_subject.csv", index=False)
    summary = result.groupby("mask").effective_psf_fwhm_mm.agg(
        n_subjects="count", median_mm="median", q25_mm=lambda x: x.quantile(.25),
        q75_mm=lambda x: x.quantile(.75), minimum_mm="min", maximum_mm="max").reset_index()
    summary.to_csv(args.output_dir / "empirical_residual_fwhm_summary.csv", index=False)
    print(summary.to_string(index=False))


def parse_fwhmx(stdout: str) -> dict[str, float]:
    """Parse ``3dFWHMx -ShowMeClassicFWHM -acf`` stdout (last two numeric lines)."""
    numeric = []
    for line in stdout.splitlines():
        parts = line.split()
        try:
            numeric.append([float(value) for value in parts])
        except ValueError:
            continue
    numeric = [values for values in numeric if len(values) == 4]
    if len(numeric) < 2:
        raise RuntimeError(f"Could not parse 3dFWHMx output:\n{stdout}")
    classic, acf = numeric[-2], numeric[-1]
    return {"classic_fwhm_x_mm": classic[0], "classic_fwhm_y_mm": classic[1],
            "classic_fwhm_z_mm": classic[2], "classic_fwhm_mm": classic[3],
            "acf_a": acf[0], "acf_b_mm": acf[1], "acf_c_mm": acf[2],
            "acf_effective_fwhm_mm": acf[3]}


def run_fwhmx(args: argparse.Namespace, image: Path, mask: Path, acf_prefix: Path) -> dict[str, float]:
    command = [str(Path(args.afni_bin) / "3dFWHMx"), "-mask", str(mask),
               "-ShowMeClassicFWHM", "-acf", str(acf_prefix), "-input", str(image)]
    result = subprocess.run(command, check=True, capture_output=True, text=True,
                            cwd=acf_prefix.parent)
    return parse_fwhmx(result.stdout)


def afni_empirical(args: argparse.Namespace) -> None:
    """Estimate effective FWHM with AFNI 3dFWHMx -acf on two noise maps.

    Noise maps: (1) tensor-fit residuals across all DWI volumes (primary),
    (2) the difference of the two b0 volumes divided by sqrt(2).
    Masks: rasterized O3 cortical ribbon within brain (primary) and brain.
    """
    cohort = pd.read_csv(args.manifest, dtype={"subject_id": str})
    selection_path = args.output_dir / "empirical_fwhm_selected_subjects.csv"
    if selection_path.is_file():
        selected_ids = pd.read_csv(selection_path, dtype={"subject_id": str}).subject_id.tolist()
    else:
        rng = np.random.default_rng(args.seed)
        selected_ids = sorted(rng.choice(cohort.subject_id.to_numpy(), size=args.n_subjects,
                                         replace=False).tolist())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"subject_id": selected_ids, "selection_seed": args.seed}).to_csv(
            selection_path, index=False)
    selected = cohort.set_index("subject_id").loc[selected_ids].reset_index()
    if args.selection_index is not None:
        selected = selected.iloc[[args.selection_index]].copy()
    for _, row in selected.iterrows():
        subject_id = row.subject_id
        source = Path(row.md_image).parent / f"{subject_id}_05_biascorrected.mif"
        brain_path = Path(row.md_image).parent / f"{subject_id}_corrected_mean_b0_brain_mask.nii.gz"
        if not source.is_file() or not brain_path.is_file():
            raise FileNotFoundError(f"Missing processed DWI or mask for {subject_id}")
        subject_dir = args.output_dir / "afni_subjects" / subject_id
        subject_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        with tempfile.TemporaryDirectory(prefix=f"f4afni_{subject_id}_") as temporary:
            temporary = Path(temporary)
            quiet = ["-force", "-quiet"]
            tensor, predicted = temporary / "tensor.mif", temporary / "predicted.mif"
            residual = temporary / "residual.nii.gz"
            subprocess.run([args.dwi2tensor, str(source), str(tensor), "-mask", str(brain_path),
                            "-predicted_signal", str(predicted), "-nthreads", str(args.threads),
                            "-quiet"], check=True)
            subprocess.run([args.mrcalc, str(source), str(predicted), "-subtract",
                            str(residual), *quiet], check=True)
            b0 = temporary / "b0.mif"
            subprocess.run([args.dwiextract, str(source), "-bzero", str(b0), *quiet], check=True)
            n_b0 = int(subprocess.run(
                [args.mrinfo, "-size", str(b0)], check=True, capture_output=True,
                text=True).stdout.split()[3])
            noise_maps = {"tensor_residual": residual}
            if n_b0 >= 2:
                b0_first, b0_second = temporary / "b0_0.mif", temporary / "b0_1.mif"
                b0_difference = temporary / "b0_difference.nii.gz"
                subprocess.run([args.mrconvert, str(b0), "-coord", "3", "0", "-axes", "0,1,2",
                                str(b0_first), *quiet], check=True)
                subprocess.run([args.mrconvert, str(b0), "-coord", "3", "1", "-axes", "0,1,2",
                                str(b0_second), *quiet], check=True)
                subprocess.run([args.mrcalc, str(b0_first), str(b0_second), "-subtract",
                                str(math.sqrt(2.0)), "-divide", str(b0_difference), *quiet],
                               check=True)
                noise_maps["b0_difference"] = b0_difference
            brain_image = nib.load(str(brain_path))
            brain = np.asanyarray(brain_image.dataobj) > 0
            ribbon = cortical_mask(row, brain.shape) & brain
            masks = {"brain": brain, "gray_matter_o3_rasterized": ribbon}
            mask_paths = {}
            for mask_name, mask in masks.items():
                mask_paths[mask_name] = temporary / f"{mask_name}.nii.gz"
                nib.save(nib.Nifti1Image(mask.astype(np.uint8), brain_image.affine,
                                         brain_image.header), str(mask_paths[mask_name]))
            for noise_name, noise_path in noise_maps.items():
                for mask_name, mask_path in mask_paths.items():
                    prefix = subject_dir / f"acf_{noise_name}_{mask_name}"
                    estimate = run_fwhmx(args, noise_path, mask_path, prefix)
                    rows.append({"subject_id": subject_id, "noise_map": noise_name,
                                 "mask": mask_name, "n_b0": n_b0,
                                 "n_mask_voxels": int(masks[mask_name].sum()), **estimate})
        pd.DataFrame(rows).to_csv(subject_dir / "afni_fwhm.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


def aggregate_afni(args: argparse.Namespace) -> None:
    selection = pd.read_csv(args.output_dir / "empirical_fwhm_selected_subjects.csv",
                            dtype={"subject_id": str})
    tables, missing = [], []
    for subject_id in selection.subject_id:
        path = args.output_dir / "afni_subjects" / subject_id / "afni_fwhm.csv"
        if path.is_file():
            tables.append(pd.read_csv(path, dtype={"subject_id": str}))
        else:
            missing.append(subject_id)
    if missing:
        raise RuntimeError(f"Missing AFNI outputs for {len(missing)} subjects: {missing}")
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(args.output_dir / "afni_fwhm_by_subject.csv", index=False)
    summary = (result.groupby(["noise_map", "mask"])
               [["acf_effective_fwhm_mm", "classic_fwhm_mm", "acf_a", "acf_b_mm", "acf_c_mm"]]
               .agg(["count", "median",
                     lambda x: x.quantile(.25), lambda x: x.quantile(.75), "min", "max"]))
    summary.columns = [f"{metric}_{stat}".replace("<lambda_0>", "q25").replace("<lambda_1>", "q75")
                       for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["is_primary"] = (summary.noise_map.eq("tensor_residual")
                             & summary["mask"].eq("gray_matter_o3_rasterized"))
    summary.to_csv(args.output_dir / "afni_fwhm_summary.csv", index=False)
    primary = summary.loc[summary.is_primary].iloc[0]
    matched = round(float(primary.acf_effective_fwhm_mm_median), 2)
    (args.output_dir / "matched_fwhm.json").write_text(json.dumps({
        "definition": "median AFNI 3dFWHMx -acf effective FWHM; tensor-fit residual; "
                      "rasterized O3 cortical ribbon within brain mask",
        "n_subjects": int(primary.acf_effective_fwhm_mm_count),
        "matched_fwhm_mm": matched,
        "q25_mm": float(primary.acf_effective_fwhm_mm_q25),
        "q75_mm": float(primary.acf_effective_fwhm_mm_q75)}, indent=2))
    print(summary.to_string(index=False))
    print(f"Matched FWHM (primary) = {matched} mm")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", type=Path, required=True)
    common.add_argument("--seed", type=int, default=DEFAULT_SEED)
    cohort = argparse.ArgumentParser(add_help=False, parents=[common])
    cohort.add_argument("--manifest", type=Path, required=True)
    cohort.add_argument("--inventory", type=Path, required=True)
    acq = sub.add_parser("acquisition", parents=[cohort]); acq.set_defaults(function=acquisition)
    sim = sub.add_parser("simulate", parents=[common])
    sim.add_argument("--shape", type=int, nargs=3, default=(80, 80, 60))
    # A 0.5-mm validation lattice resolves the smallest requested 1-mm kernel;
    # validation on a 2-mm lattice would alias sub-voxel kernels toward zero.
    sim.add_argument("--voxel-sizes", type=float, nargs=3, default=(.5, .5, .5))
    sim.add_argument("--realizations", type=int, default=100); sim.set_defaults(function=simulate)
    emp = sub.add_parser("empirical", parents=[cohort])
    emp.add_argument("--n-subjects", type=int, default=30)
    emp.add_argument("--selection-index", type=int)
    emp.add_argument("--dwi2tensor", default="dwi2tensor")
    emp.add_argument("--mrcalc", default="mrcalc")
    emp.add_argument("--threads", type=int, default=2); emp.set_defaults(function=empirical)
    aggregate = sub.add_parser("aggregate-empirical", parents=[common])
    aggregate.set_defaults(function=aggregate_empirical)
    afni = sub.add_parser("afni", parents=[cohort])
    afni.add_argument("--n-subjects", type=int, default=30)
    afni.add_argument("--selection-index", type=int)
    afni.add_argument("--afni-bin", default="/home/apps/afni/abin")
    for tool in ("dwi2tensor", "mrcalc", "dwiextract", "mrconvert", "mrinfo"):
        afni.add_argument(f"--{tool}", default=tool)
    afni.add_argument("--threads", type=int, default=2); afni.set_defaults(function=afni_empirical)
    afni_aggregate = sub.add_parser("aggregate-afni", parents=[common])
    afni_aggregate.set_defaults(function=aggregate_afni)
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.function(arguments)
