#!/usr/bin/env bash
# Rerun the original ADRC DWI preprocessing up to eddy, with QC output only.
#
# Steps and arguments match 01_preprocessing/dwi/ADRC/preprocess_dwi.sh:
# mrconvert -fslgrad, dwidenoise, mrdegibbs, mean forward b0 + reverse b0 pair,
# dwifslpreproc -pe_dir -rpe_pair -se_epi -readout_time with eddy options
# "--repol --slm=linear". Additions (output/threading only): --cnr_maps (needed
# for CNR), OMP_NUM_THREADS (this eddy has no --nthr), and -eddyqc_all (eddy QC files and eddy_quad). Only the QC
# directory and logs are kept; intermediates are deleted. Existing processed
# data are never written.
#
# Usage: eddy_qc_rerun.sh MANIFEST_CSV ROW_INDEX NTHREADS
set -euo pipefail
export OMP_NUM_THREADS="${3:-1}"
manifest="$1"; row="$2"; nthr="${3:-1}"
read -r subject dwi bvec bval pe_dir readout out reverse < <(
  /home/apps/ubuntu-22.04/anaconda3/bin/python - "$manifest" "$row" <<'EOF'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1], dtype={"subject_id": str}).iloc[int(sys.argv[2])]
print(r.subject_id, r.dwi, r.bvec, r.bval, r.pe_dir, r.readout_time, r.output_dir, r.reverse_b0)
EOF
)
case "$out" in /mnt/newStor/paros/paros_WORK/xintong/results/qc/eddy_qc_rerun/*) ;; *) echo "Unsafe output dir $out" >&2; exit 1;; esac
if [[ -s "$out/qc/quad/qc.json" ]]; then echo "$subject already done"; exit 0; fi
work="$out/work"
rm -rf "$work" "$out/qc"
mkdir -p "$work"
echo "Subject $subject PE $pe_dir readout $readout"
mrconvert "$dwi" "$work/raw.mif" -fslgrad "$bvec" "$bval" -force -quiet
dwidenoise "$work/raw.mif" "$work/denoised.mif" -noise "$work/noise.mif" -force -quiet
mrdegibbs "$work/denoised.mif" "$work/degibbs.mif" -force -quiet
dwiextract "$work/degibbs.mif" -bzero - -quiet | mrmath - mean "$work/forward_b0.nii.gz" -axis 3 -force -quiet
mrcat "$work/forward_b0.nii.gz" "$reverse" "$work/se_epi_pair.nii.gz" -axis 3 -force -quiet
dwifslpreproc "$work/degibbs.mif" "$work/preprocessed.mif" \
  -pe_dir "$pe_dir" -rpe_pair -se_epi "$work/se_epi_pair.nii.gz" -readout_time "$readout" \
  -eddy_options " --repol --slm=linear --cnr_maps " \
  -eddyqc_all "$out/qc" -scratch "$work/scratch" -force
if [[ ! -s "$out/qc/quad/qc.json" ]]; then echo "eddy_quad output missing" >&2; exit 1; fi
rm -rf "$work"
echo "done $subject"
