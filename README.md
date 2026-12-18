# Pre-Recon-DWI-Denoise-Pipeline

Coil-domain (tensor) MP-PCA denoising of Siemens raw diffusion MRI data. The pipeline reads a raw
`.dat` (TWIX) file, denoises the multi-channel data in the image domain before reconstruction, and
writes a `.dat` file with the same structure, which can then be reconstructed with the vendor's
own (offline) reconstruction.

This is the pipeline described in:

> J. Robertson et al., *Pre- versus post-reconstruction denoising of multi-coil diffusion MRI*,
> Magnetic Resonance in Medicine (under review).

The denoiser is a Python port of tensor MP-PCA (`denoise_recursive_tensor.m`) from
J. L. Olesen, A. Ianus, L. Østergaard, N. Shemesh and S. N. Jespersen, *Tensor denoising of
multidimensional MRI data*, Magn. Reson. Med. 89(3), 2023, doi:10.1002/mrm.29478.

## What it does

Each set of readouts (imaging data, and optionally the parallel-imaging and slice-acceleration
reference scans) is denoised on its own, slice by slice:

```
k-space [Col, Lin, Cha, Vol, TE] -> IFFT -> noise whitening -> [remove smooth phase]
  -> circular padding along phase encoding -> tensor MP-PCA -> crop -> [restore phase]
  -> unwhitening -> FFT -> written back into the original readouts
```

- Only the acquired phase-encoding lines are used, so the coil images are aliased when in-plane
  acceleration is used. Partial Fourier acquisitions are supported.
- Noise whitening uses the noise-adjustment scans stored in the raw file.
- Noise scans, phase-correction navigators, feedback and sync data are never modified.
- Several raw files (for example different echo times) can be denoised jointly as an extra
  tensor dimension.

## Files

| File | Purpose |
|---|---|
| `run_raw2raw.py` | Settings and start script: edit this file, then run it |
| `raw2raw_core.py` | The pipeline |
| `denoise_recursive_tensor.py` | Tensor MP-PCA denoiser (port of Olesen et al., 2023) |

## Requirements

Python 3 with `numpy`, `scipy` and `twixtools`(https://github.com/pehses/twixtools).
Tested with Python 3.12.7, numpy 1.26.4, scipy 1.13.1 and twixtools 0.24.

```
pip install numpy scipy
pip install git+https://github.com/pehses/twixtools.git
```

## Example data

A raw phantom scan (Siemens TWIX, 467 MB) for trying the pipeline is attached to the
[v1.1 release](https://github.com/KCL-Translational-MRI/Pre-Recon-DWI-Denoise-Pipeline/releases/tag/v1.1):

https://github.com/KCL-Translational-MRI/Pre-Recon-DWI-Denoise-Pipeline/releases/download/v1.1/Phantom.dat

Spherical phantom scanned on a Siemens MAGNETOM Free.Max (0.55 T, syngo MR XA60) with the product
2D single-shot EPI diffusion sequence (`ep2d_diff`): 15 receive channels (Contour M and spine
coils), 30 slices of 4 mm, FOV 380 × 319 mm, matrix 150 × 126, GRAPPA R = 2 (28 reference
lines), 6/8 partial Fourier, TR/TE = 7400/126 ms, 8 b-values (0, 100, 250, 500, 750, 1000,
1500, 2000 s/mm²) along a single diagonal direction, 1 average (8 volumes).

To run it, set `INPUT_FILES` in `run_raw2raw.py` to the downloaded file and follow the steps under Usage. We recommend a window size of 3x3 or 5x5 for speed.

## Usage

1. Put the three files in one folder.

2. In `run_raw2raw.py`, set `INPUT_FILES` and `OUTPUT_DIR`, then set `PASS_THROUGH_CHECK = True`
   and run:
   ```
   python run_raw2raw.py
   ```
   Nothing is denoised and no file is written. The start-up report lists which readouts will be
   denoised and which are left untouched, and checks that every selected readout survives the
   full read, transform and write-back round trip.
3. Set `PASS_THROUGH_CHECK = False` and run again to denoise. The output file is as large as the
   input, and the free space in `OUTPUT_DIR` is checked first. Existing output is never
   overwritten.

Run from a terminal or Anaconda Prompt. With `N_WORKERS > 1`, Spyder may hide errors raised in the
worker processes.

The output is named `<input>_denoised.dat`, with `_pc<sigma>` added when phase correction is on
and `_matrix` or `_order...` (e.g. `_orderVC-R`) when a non-default unfolding is used.

## Main settings

| Setting | Default | Meaning |
|---|---|---|
| `WINDOW` | `(5, 5)` | Patch size (readout, phase encoding) in voxels, odd numbers. The number of voxels in a patch should stay close to the number of diffusion-weighted volumes. |
| `WINDOW_MODE` | `"manual"` | `"auto"` chooses a window per slice with at least `WINDOW_TARGET_VOX` voxels (default: volumes × files). |
| `UNFOLD_MODE` | `"tensor"` | `"tensor"`: recursive tensor MP-PCA. `"matrix"`: one SVD per patch. |
| `UNFOLD_ORDER` | `"size"` | Order of the tensor unfoldings: patch first, then the other dimensions by size. |
| `SHRINK` | `True` | Optimal (Frobenius-loss) shrinkage of the retained singular values. |
| `PHASE_CORRECT` | `False` | Remove a smooth phase from each whitened coil image before denoising and restore it afterwards (see below). |
| `PHASE_SIGMA` | `4.0` | Standard deviation of the Gaussian used for the phase estimate, in voxels of the reconstructed image. |
| `DENOISE_ACS`, `DENOISE_SMS_REF` | `False` | Also denoise the parallel-imaging and slice-acceleration reference scans, each as its own k-space. |
| `EXCLUDE_REPS`, `ONLY_SLICES` | | Leave repetitions out of the denoising, or denoise only some slices (for quick tests). |
| `N_WORKERS` | `1` | Slices denoised in parallel. |

Every setting is described next to it in `run_raw2raw.py`.

### Phase correction

With `PHASE_CORRECT = True`, the phase of a Gaussian-smoothed copy of each coil image is removed
before denoising and restored afterwards, as in the simulations of the paper (`PHASE_SIGMA = 4`).
The estimate is made from the noisy coil image itself, so a small fraction of the noise can be
retained as signal, more so with larger windows. Rapid phase variation, and the phases of
anatomy that overlap through aliasing, are not captured by a smooth estimate.

## Scope

- Siemens raw data read with twixtools; 2D Cartesian acquisitions with regular in-plane
  undersampling, with or without partial Fourier.
- 3D (partition-encoded) data are detected and left untouched.
- Slice-accelerated (SMS) imaging data and acquisition settings beyond those described in the
  paper have not been validated.
- Retrospective use only: the denoised raw file is reconstructed offline.

## Licence

MIT (see `LICENSE`).
