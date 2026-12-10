# -*- coding: utf-8 -*-
"""
Settings and start script for the raw-data denoising pipeline (raw2raw_core.py).

Keep this file, raw2raw_core.py and denoise_recursive_tensor.py in one folder, then run
    python run_raw2raw.py
from a terminal / Anaconda Prompt (with N_WORKERS > 1, Spyder may hide worker errors).

First run on a new kind of data
    1. Set PASS_THROUGH_CHECK = True and run. Nothing is denoised and NO file is written, so it
       needs no disk space. It lists what the file contains, which readouts would be denoised and
       which are never modified, and checks that every selected readout survives the full
       read -> transform -> write-back round trip.
    2. Set PASS_THROUGH_CHECK = False and run again to denoise. The output is as large as the input;
       the free space in OUTPUT_DIR is checked before any work starts. Existing output is never
       overwritten.

What is denoised
    DENOISE_IMAGE    the imaging data.
    DENOISE_ACS      the in-plane parallel-imaging reference lines, as their own k-space. Works
                     for a separate reference prescan (e.g. ep2d_diff) and for an integrated ACS
                     block inside the image k-space (e.g. tse); the start-up report says which.
    DENOISE_SMS_REF  the slice-acceleration single-band reference, as its own k-space.
    SHARED_ACS_LINES_FROM  integrated ACS only: lines that belong to both the image and the ACS
                     block are denoised in both passes but stored once. 'image' writes the image
                     pass's version (image data stay self-consistent); 'acs' writes the ACS pass's.
    Noise scans, phase-correction navigators, feedback and sync data are never modified.

Everything else is explained next to the setting. Settings left out fall back to the defaults in
raw2raw_core.DEFAULTS.
"""
from pathlib import Path

import raw2raw_core

# ---- Files -------------------------------------------------------------------
INPUT_FILES = [
    Path(r"path\to\meas.dat"),
    # add more files (e.g. other echoes) to denoise them jointly
]
OUTPUT_DIR = Path(r"path\to\output")

# ---- Run mode ----------------------------------------------------------------
PASS_THROUGH_CHECK = False       # True: check only, no output file | False: denoise and write

# ---- What to denoise ---------------------------------------------------------
DENOISE_IMAGE = True
DENOISE_ACS = False
DENOISE_SMS_REF = False
SHARED_ACS_LINES_FROM = "image"  # 'image' | 'acs' (integrated ACS only)

# ---- Window ------------------------------------------------------------------
WINDOW_MODE = "manual"          # image data: 'manual' -> WINDOW | 'auto' -> chosen per slice
WINDOW = (9, 9)                 # (readout, phase-encode) voxels, odd numbers
WINDOW_TARGET_VOX = None        # 'auto': at least this many voxels; None -> volumes x files
REF_WINDOW = None               # ACS / SMS reference: None -> auto, with at least
                                # max(volumes, coils) voxels | or e.g. (5, 5)
WINDOW_MAX = 15                 # 'auto': largest edge length considered
WINDOW_EXCESS_WEIGHT = 0.5      # 'auto': penalty on voxels beyond the target
PIXEL_ASPECT_OVERRIDE = None    # 'auto': PE/RO physical pixel-size ratio; None -> from the header

# ---- Denoiser ----------------------------------------------------------------
CENTER_ASSIGN = False           # True: each patch writes only its centre voxel
                                # False: overlapping patch estimates are averaged
UNFOLD_MODE = "tensor"          # 'tensor': one SVD per unfolding | 'matrix': one SVD per patch
UNFOLD_ORDER = "size"           # 'size': patch first, then the other dims by descending size, or a
                                # tuple of "Vox", "Cha", "Rep", "TE", e.g. ("Vox+Cha", "Rep")
SHRINK = True                   # optimal (Frobenius) shrinkage of the kept singular values

# ---- Phase correction (image data only) ----------------------------------------
PHASE_CORRECT = False           # remove a smooth phase per coil image before denoising, restore after
PHASE_SIGMA = 4.0               # Gaussian SD in voxels of the full image grid: number or (RO, PE)

# ---- Noise whitening ---------------------------------------------------------
DO_WHITEN = True
NOISE_SOURCE = "all"            # 'all': noise scans of every measurement in the file
                                # 'own': only those of the measurement being denoised

# ---- Data selection ----------------------------------------------------------
MEAS_INDEX = None               # None -> the measurement with the most image readouts (0-based)
EXCLUDE_REPS = []               # Rep counter values left out of image denoising (written unchanged)
ONLY_SLICES = None              # None = all | e.g. {12}: only these slice numbers (quick test)

# ---- Speed -------------------------------------------------------------------
N_WORKERS = 4                   # slices denoised in parallel; 1 = serial
BLAS_THREADS_PER_WORKER = 1     # keep 1 when N_WORKERS > 1
SVD_METHOD = "gram"             # 'gram' (fast) | 'lapack'


if __name__ == "__main__":
    raw2raw_core.run({k: v for k, v in dict(globals()).items() if k in raw2raw_core.DEFAULTS})
