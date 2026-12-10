# -*- coding: utf-8 -*-
"""
raw2raw_core - coil-domain (tensor) MP-PCA denoising of Siemens TWIX raw data
=============================================================================

Reads a .dat file, denoises the raw k-space data and writes a .dat file of the same structure,
ready for the vendor reconstruction. Settings live in run_raw2raw.py; this module does the work.

How the data are organised
--------------------------
Every readout is sorted by its flags into one of these kinds:

  image    imaging readouts, including ACS lines that are also image lines (PATREFANDIMASCAN)
  acs      in-plane parallel-imaging reference lines (PATREFSCAN). Lines that are also image
           lines are part of this k-space too, so an integrated ACS block is complete.
  smsref   slice-acceleration single-band reference (SLICE_ACCEL_REFSCAN)
  -        everything else (noise, phase-correction navigators, feedback, sync data, readouts with
           flags this script does not know) is never modified, and is listed at start-up.

Readouts of one kind with the same number of samples and channels form a "set". Each set is
denoised on its own, slice by slice, as its own k-space:

  k-space [Col, Lin, Cha, Vol, TE]  ->  IFFT(Col, Lin)  ->  whiten  ->  [remove smooth phase]
  ->  wrap-pad Lin  ->  MP-PCA  ->  crop  ->  [restore phase]  ->  unwhiten  ->  FFT  ->  write back

  Lin  the lines the set acquired in that slice. They must lie on a regular grid (every R-th line),
       so that the IFFT gives a proper (aliased) image; otherwise the slice is left untouched.
  Vol  every combination of the Rep, Ave, Eco, Set, Phs and Ida..Ide counters is one volume.
       A volume that does not have the slice's usual set of lines (e.g. a truncated last volume)
       is left out of the denoising and written back unchanged.
  TE   one entry per input file (several files are denoised jointly).

Integrated (embedded) ACS: the lines shared between the image and the ACS k-space are denoised in
both, but can be written only once. SHARED_ACS_LINES_FROM chooses which version is written.

Not supported: 3D (partition-encoded) sets are detected and left untouched.

Requires numpy, scipy, twixtools and denoise_recursive_tensor.py (next to this file).
"""
import copy
import os
import shutil
import sys
import time
import warnings
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np
import scipy.fft as spfft

from denoise_recursive_tensor import denoise_recursive_tensor

# =============================================================================
# SETTINGS (defaults; run_raw2raw.py overrides them)
# =============================================================================
DEFAULTS = dict(
    INPUT_FILES=[],                 # one .dat, or several (e.g. echoes) to denoise jointly
    OUTPUT_DIR=None,
    # ---- what to denoise ----
    DENOISE_IMAGE=True,
    DENOISE_ACS=False,
    DENOISE_SMS_REF=False,
    SHARED_ACS_LINES_FROM="image",  # integrated ACS: 'image' | 'acs' pass supplies the shared lines
    # ---- window ----
    WINDOW_MODE="manual",           # image: 'manual' -> WINDOW | 'auto' -> chosen per slice
    WINDOW=(5, 5),                  # (readout, phase-encode) voxels, odd
    WINDOW_TARGET_VOX=None,         # 'auto': minimum voxels; None -> volumes x files
    REF_WINDOW=None,                # ACS / SMS reference: None -> auto (>= max(volumes, coils) voxels)
    WINDOW_MAX=15,
    WINDOW_EXCESS_WEIGHT=0.5,
    PIXEL_ASPECT_OVERRIDE=None,     # 'auto': PE/RO physical pixel ratio; None -> from the header
    # ---- denoiser ----
    CENTER_ASSIGN=False,            # True: each patch writes only its centre voxel
    UNFOLD_MODE="tensor",           # 'tensor' | 'matrix'
    UNFOLD_ORDER="size",            # 'size' | tuple of "Vox", "Cha", "Rep", "TE" ("Vox+Cha" merges)
    SHRINK=True,                    # optimal (Frobenius) shrinkage of the kept singular values
    SVD_METHOD="gram",              # 'gram' (fast) | 'lapack'
    SKIP_PAD_PATCHES=True,
    # ---- phase correction (image only) ----
    PHASE_CORRECT=False,
    PHASE_SIGMA=4.0,                # voxels of the full image grid: number or (RO, PE)
    # ---- noise whitening ----
    DO_WHITEN=True,
    NOISE_SOURCE="all",             # 'all' measurements in the file | 'own' measurement only
    COV_EPS=1e-8,
    # ---- data selection ----
    MEAS_INDEX=None,                # None -> the measurement with the most image readouts
    EXCLUDE_REPS=[],                # Rep counter values left out of image denoising
    ONLY_SLICES=None,               # None = all | e.g. {12}: only these slice numbers (all sets)
    EXTRA_HARMLESS_FLAGS=[],        # flags to ignore when sorting readouts (see start-up report)
    # ---- run ----
    PASS_THROUGH_CHECK=False,       # True: no denoising, NO output file; verifies the round trip
    N_WORKERS=1,
    BLAS_THREADS_PER_WORKER=1,
    KEEP_FILE_OPEN=True,
)

VOLUME_COUNTERS = ("Rep", "Ave", "Eco", "Set", "Phs", "Ida", "Idb", "Idc", "Idd", "Ide")

# readouts carrying any of these are never modified
UNTOUCHED_FLAGS = frozenset({
    "ACQEND", "SYNCDATA", "NOISEADJSCAN", "PHASCOR", "SLICE_ACCEL_PHASCOR", "RTFEEDBACK",
    "HPFEEDBACK", "REFPHASESTABSCAN", "PHASESTABSCAN", "B1_CONTROLLOOP", "PACE", "CT_NORMALIZE",
    "RETRO_DUMMYSCAN", "noname60"})
KIND_FLAGS = frozenset({"PATREFSCAN", "PATREFANDIMASCAN", "SLICE_ACCEL_REFSCAN"})
# bookkeeping flags that do not change what a readout is
HARMLESS_FLAGS = frozenset({
    "REFLECT", "ONLINE", "OFFLINE", "FIRSTSCANINSLICE", "LASTSCANINSLICE", "LASTSCANINMEAS",
    "LASTSCANINCONCAT", "LASTMEASUREDLINE", "PHASEFFT", "D3FFT", "SHARENOW", "POSTSHAREDLINE",
    "RAWDATACORRECTION", "SWAPPED", "SKIP_ONLINE_PHASCOR", "SKIP_REGRIDDING", "TREFFECTIVEBEGIN",
    "TREFFECTIVEEND", "FIRST_SCAN_IN_BLADE", "LAST_SCAN_IN_BLADE", "LAST_BLADE_IN_TR", "MDH_VOP",
    "SCAN_FIRST", "SCAN_LAST", "SIGNREV", "SCANSCALEFACTOR", "SLC_AVERAGED"})
KIND_LABEL = dict(image="IMAGE", acs="ACS", smsref="SMS-REF")
_BLAS_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def make_cfg(settings):
    """Defaults + user settings -> validated config dict (plain types; sent to the workers)."""
    unknown = sorted(set(settings) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown setting(s): {unknown}. Known: {sorted(DEFAULTS)}")
    c = dict(DEFAULTS)
    c.update(settings)
    c["INPUT_FILES"] = [Path(f) for f in ([c["INPUT_FILES"]] if isinstance(c["INPUT_FILES"], (str, Path))
                                          else c["INPUT_FILES"])]
    if not c["INPUT_FILES"]:
        raise ValueError("INPUT_FILES is empty")
    if c["OUTPUT_DIR"] is None and not c["PASS_THROUGH_CHECK"]:
        raise ValueError("OUTPUT_DIR is not set")

    def _choice(name, options):
        if c[name] not in options:
            raise ValueError(f"{name} must be one of {options}, not {c[name]!r}")
    _choice("WINDOW_MODE", ("manual", "auto"))
    _choice("UNFOLD_MODE", ("tensor", "matrix"))
    _choice("SVD_METHOD", ("gram", "lapack"))
    _choice("SHARED_ACS_LINES_FROM", ("image", "acs"))
    _choice("NOISE_SOURCE", ("all", "own"))
    for name in ("WINDOW", "REF_WINDOW"):
        w = c[name]
        if w is None and name == "REF_WINDOW":
            continue
        w = tuple(int(v) for v in w)[:2]
        if len(w) != 2 or any(v < 1 or v % 2 == 0 for v in w):
            raise ValueError(f"{name} must be two odd numbers (readout, phase-encode), not {c[name]!r}")
        c[name] = w
    c["PHASE_SIGMA"] = phase_sigma_pair(c["PHASE_SIGMA"]) if c["PHASE_CORRECT"] else None
    if c["UNFOLD_ORDER"] != "size":
        c["UNFOLD_ORDER"] = tuple(c["UNFOLD_ORDER"])
        _order_groups_checked(c["UNFOLD_ORDER"])
    c["EXCLUDE_REPS"] = sorted({int(r) for r in (c["EXCLUDE_REPS"] or [])})
    c["ONLY_SLICES"] = sorted({int(s) for s in c["ONLY_SLICES"]}) if c["ONLY_SLICES"] else None
    c["N_WORKERS"] = max(1, int(c["N_WORKERS"]))
    c["EXTRA_HARMLESS_FLAGS"] = sorted(set(c["EXTRA_HARMLESS_FLAGS"] or []))
    return c


# =============================================================================
# MATH HELPERS
# =============================================================================
def compute_whitening(noise_matrix, cov_eps=1e-8):
    """Whitening matrix W and its inverse L (Cholesky factor of the noise covariance).
    noise_matrix: [Cha, Nsamples] complex. Returns (W, L) complex64."""
    nCha = noise_matrix.shape[0]
    X = noise_matrix - np.mean(noise_matrix, axis=1, keepdims=True)
    Sigma = (X @ X.conj().T) / max(X.shape[1] - 1, 1)
    Sigma = 0.5 * (Sigma + Sigma.conj().T)
    Sigma += cov_eps * (np.trace(Sigma).real / nCha) * np.eye(nCha)
    L = np.linalg.cholesky(Sigma)
    W = np.linalg.inv(L)
    return W.astype(np.complex64), L.astype(np.complex64)


def apply_coil_matrix(X, M, cha_axis):
    """Multiply the coil axis of X by the matrix M (x -> M x for every coil vector)."""
    Xm = np.moveaxis(X, cha_axis, -1)
    return np.moveaxis(Xm @ M.T, -1, cha_axis)


def fft2c(x, ax1=0, ax2=1):
    """Centred FFT along two axes (exact inverse of ifft2c for any size)."""
    y = spfft.ifftshift(spfft.fft(spfft.fftshift(x, axes=[ax1]), axis=ax1, norm="backward"), axes=[ax1])
    return spfft.ifftshift(spfft.fft(spfft.fftshift(y, axes=[ax2]), axis=ax2, norm="backward"), axes=[ax2])


def ifft2c(x, ax1=0, ax2=1):
    """Centred IFFT along two axes."""
    y = spfft.ifftshift(spfft.ifft(spfft.fftshift(x, axes=[ax1]), axis=ax1, norm="backward"), axes=[ax1])
    return spfft.ifftshift(spfft.ifft(spfft.fftshift(y, axes=[ax2]), axis=ax2, norm="backward"), axes=[ax2])


def phase_sigma_pair(sigma):
    """PHASE_SIGMA as a (RO, PE) pair of positive floats."""
    s = (sigma, sigma) if np.isscalar(sigma) else tuple(sigma)
    if len(s) != 2 or not all(np.isfinite(v) and v > 0 for v in s):
        raise ValueError(f"PHASE_SIGMA must be a positive number or (sigma_RO, sigma_PE), not {sigma!r}")
    return float(s[0]), float(s[1])


def gauss_transfer(n, sigma_px, dc):
    """k-space weights (zero frequency at index `dc`) of a circular Gaussian smoothing with SD
    `sigma_px` pixels, truncated at 2 SD and normalised."""
    r = int(np.ceil(2.0 * sigma_px))
    m = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (m / sigma_px) ** 2)
    h = np.zeros(n)
    np.add.at(h, m % n, g / g.sum())
    H = np.real(np.fft.fft(h))
    return H[(np.arange(n) - int(dc)) % n].astype(np.float32)


def smooth_phase(I, sigma_px, dc):
    """Phase of every image in I [Col, Lin, ...] after Gaussian smoothing along axes 0 and 1."""
    k = fft2c(I, 0, 1)
    for ax in (0, 1):
        shape = [1] * k.ndim
        shape[ax] = k.shape[ax]
        k = k * gauss_transfer(k.shape[ax], sigma_px[ax], dc[ax]).reshape(shape)
    return np.angle(ifft2c(k, 0, 1)).astype(np.float32)


# =============================================================================
# UNFOLDING ORDER
# =============================================================================
_ORDER_AXES = {"Cha": 3, "Rep": 4, "TE": 5}       # axes of [Col, Lin, 1, Cha, Vol, TE]


def _order_groups(order):
    groups = []
    for item in order:
        if isinstance(item, str):
            groups.append([n.strip() for n in item.split("+")])
        else:
            groups.append([str(n).strip() for n in item])
    return groups


def _order_groups_checked(order):
    groups = _order_groups(order)
    names = [n for g in groups for n in g]
    unknown = [n for n in names if n != "Vox" and n not in _ORDER_AXES]
    if unknown or "Vox" not in names or len(set(names)) != len(names):
        raise ValueError(f"UNFOLD_ORDER {order!r}: names must be distinct, from Vox/Cha/Rep/TE, "
                         f"and include 'Vox'")
    return groups


def select_indices(full_shape, unfold_mode, unfold_order):
    """Index groups for the denoiser, referring to the array with singleton non-spatial axes
    squeezed out. full_shape = [Col, Lin, 1, Cha, Vol, TE]."""
    kept = [ax for ax in range(len(full_shape)) if ax < 3 or full_shape[ax] > 1]
    new = {old: i for i, old in enumerate(kept)}
    nonsp = [ax for ax in kept if ax >= 3]
    by_size = sorted(nonsp, key=lambda ax: -full_shape[ax])
    if unfold_mode == "matrix":
        return [[0, 1, 2]] + ([[new[ax] for ax in nonsp]] if nonsp else [])
    if unfold_order == "size":
        return [[0, 1, 2]] + [[new[ax]] for ax in by_size]
    out, used = [], set()
    for g in _order_groups_checked(unfold_order):
        idx = []
        for n in g:
            if n == "Vox":
                idx += [0, 1, 2]
            elif _ORDER_AXES[n] in nonsp:
                idx.append(new[_ORDER_AXES[n]])
                used.add(_ORDER_AXES[n])
        if idx:
            out.append(idx)
    return out + [[new[ax]] for ax in by_size if ax not in used]


def describe_indices(indices, full_shape, window):
    """e.g. 'Vox(25) -> Rep(36) -> Cha(15)' or 'Vox x Cha(375) -> Rep(36)'."""
    names = ["Col", "Lin", "Sli", "Cha", "Rep", "TE"]
    kept = [ax for ax in range(len(full_shape)) if ax < 3 or full_shape[ax] > 1]
    vox = int(window[0] * window[1])
    parts = []
    for g in indices:
        others = [kept[i] for i in g if i > 2]
        n = int(np.prod([full_shape[ax] for ax in others])) if others else 1
        label = " x ".join((["Vox"] if 0 in g else []) + [names[ax] for ax in others])
        parts.append(f"{label}({n * (vox if 0 in g else 1)})")
    return " -> ".join(parts)


def order_tag(cfg):
    if cfg["UNFOLD_MODE"] == "matrix":
        return "_matrix"
    if cfg["UNFOLD_ORDER"] == "size":
        return ""
    letter = {"Vox": "V", "Cha": "C", "Rep": "R", "TE": "T"}
    return "_order" + "-".join("".join(letter[n] for n in g) for g in _order_groups(cfg["UNFOLD_ORDER"]))


def phase_tag(cfg):
    if not cfg["PHASE_CORRECT"]:
        return ""
    s_ro, s_pe = cfg["PHASE_SIGMA"]
    return f"_pc{s_ro:g}" if s_ro == s_pe else f"_pc{s_ro:g}x{s_pe:g}"


# =============================================================================
# WINDOW
# =============================================================================
def _odd_floor(n):
    n = int(n)
    return n if n % 2 else n - 1


def choose_window(target_vox, pix_aspect, wmax, excess_weight, nCol, nLin):
    """Odd (w_ro, w_pe) with at least target_vox voxels and the most square physical footprint.
    Score = |log(RO extent / PE extent)| + excess_weight * (n_vox - target)/target."""
    target_vox = max(int(target_vox), 9)
    ro_max, pe_max = _odd_floor(min(wmax, nCol)), _odd_floor(min(wmax, nLin))
    best = None
    for w_ro in range(3, ro_max + 1, 2):
        for w_pe in range(3, pe_max + 1, 2):
            n = w_ro * w_pe
            if n < target_vox:
                continue
            score = abs(np.log(w_ro / (w_pe * pix_aspect))) + excess_weight * (n - target_vox) / target_vox
            if best is None or score < best[0]:
                best = (score, w_ro, w_pe)
    if best is None:                                   # target out of reach: largest window allowed
        return (max(1, ro_max), max(1, pe_max))
    return (best[1], best[2])


def pixel_aspect(geom, nCol, nLin, step, override=None):
    """PE/RO physical pixel-size ratio of the coil image built from nLin lines spaced `step` apart.
    RO pixel = OS*FOV_ro/nCol, PE pixel = FOV_pe/(step*nLin). (Phase oversampling is ignored.)"""
    if override is not None:
        return float(override)
    ratio = 1.0
    if geom.get("fov_ro") and geom.get("fov_pe"):
        ratio = float(geom["fov_pe"]) / float(geom["fov_ro"])
    return ratio * nCol / (geom.get("os", 2.0) * step * max(nLin, 1))


# =============================================================================
# DENOISING ONE SLICE OF ONE SET  (runs in the worker processes)
# =============================================================================
def denoise_block(k, p):
    """Denoise one k-space block.

    k  [nCol, nLin, nCha, nVol, nTE] complex64: every line is acquired, lines are `step` apart.
    p  dict: cfg, kind, step, geom, n_pe_full, W / L (per-file lists or None), identity.
    Returns (denoised k, info dict)."""
    cfg = p["cfg"]
    nCol, nLin, nCha, nVol, nTE = k.shape
    step = int(p["step"])
    info = dict(nLin=nLin, step=step, nVol=nVol)

    # ---- window ----
    aspect = pixel_aspect(p["geom"], nCol, nLin, step, cfg["PIXEL_ASPECT_OVERRIDE"])
    if p["kind"] == "image" and cfg["WINDOW_MODE"] == "manual":
        window = cfg["WINDOW"]
    elif p["kind"] != "image" and cfg["REF_WINDOW"] is not None:
        window = cfg["REF_WINDOW"]
    else:
        if p["kind"] == "image":
            target = cfg["WINDOW_TARGET_VOX"] or nVol * nTE
        else:
            target = max(nVol * nTE, nCha)
        window = choose_window(target, aspect, cfg["WINDOW_MAX"], cfg["WINDOW_EXCESS_WEIGHT"], nCol, nLin)
    window = (min(window[0], _odd_floor(nCol)), min(window[1], _odd_floor(nLin)))
    info.update(window=window, pix_aspect=float(aspect))

    # k-space centre (for the phase-smoothing kernel)
    dc_col = int(np.argmax(np.abs(k).mean(axis=(1, 2, 3, 4))))
    dc_lin = int(np.argmax(np.abs(k).mean(axis=(0, 2, 3, 4))))

    # ---- image domain, whitened ----
    I = ifft2c(k, 0, 1)[:, :, np.newaxis]              # [Col, Lin, 1, Cha, Vol, TE]
    W, L = p.get("W"), p.get("L")
    if W is not None:
        for t in range(nTE):
            I[..., t] = apply_coil_matrix(I[..., t], W[t], cha_axis=3)

    # ---- phase correction (image sets only; after whitening) ----
    phi = None
    if cfg["PHASE_CORRECT"] and p["kind"] == "image":
        s_ro, s_pe = cfg["PHASE_SIGMA"]
        # sigma is in voxels of the full image grid; a PE pixel here is n_pe_full/(step*nLin) of those
        n_full = p.get("n_pe_full") or step * nLin
        sigma_px = (s_ro, max(s_pe * step * nLin / n_full, 1e-3))
        phi = smooth_phase(I, sigma_px, (dc_col, dc_lin))
        I = I * np.exp(-1j * phi).astype(np.complex64)
        info["phase_sigma_px"] = tuple(round(float(v), 2) for v in sigma_px)

    full_shape = I.shape
    indices = select_indices(full_shape, cfg["UNFOLD_MODE"], cfg["UNFOLD_ORDER"])
    info["unfold"] = describe_indices(indices, full_shape, window)

    # ---- wrap-pad the phase-encode direction (the aliased image is periodic there) ----
    ext = int(np.ceil(1.5 * window[1]))
    I = np.pad(I, ((0, 0), (ext, ext)) + ((0, 0),) * 4, mode="wrap")
    mask = np.ones(I.shape[:3], dtype=bool)
    if cfg["SKIP_PAD_PATCHES"] and cfg["CENTER_ASSIGN"]:
        mask[:, :ext] = False                           # centre voxel is cropped below anyway
        mask[:, -ext:] = False

    # ---- denoise ----
    squeeze_axes = tuple(ax for ax in range(3, I.ndim) if I.shape[ax] == 1)
    patch = np.squeeze(I, axis=squeeze_axes) if squeeze_axes else I
    del I
    if p.get("identity"):
        patch_den, sig2 = patch, np.full(patch.shape[:3], np.nan)
    else:
        patch_den, sig2, _, _ = denoise_recursive_tensor(
            patch, (window[0], window[1], 1), indices=indices, mask=mask,
            center_assign=bool(cfg["CENTER_ASSIGN"]), svd=cfg["SVD_METHOD"],
            opt_shrink=bool(cfg["SHRINK"]), progress=False)
    del patch
    for ax in squeeze_axes:
        patch_den = np.expand_dims(patch_den, axis=ax)
    I = patch_den[:, ext:-ext]
    sig2 = sig2[:, ext:-ext, 0]
    info["sigma2_median"] = float(np.nanmedian(sig2)) if np.any(np.isfinite(sig2)) else float("nan")

    # ---- back to k-space ----
    if phi is not None:
        I = I * np.exp(1j * phi).astype(np.complex64)
    if L is not None:
        I = np.array(I, dtype=np.complex64)
        for t in range(nTE):
            I[..., t] = apply_coil_matrix(I[..., t], L[t], cha_axis=3)
    out = fft2c(np.squeeze(I, axis=2), 0, 1).astype(np.complex64, copy=False)
    return out, info


def _job(k, p):
    """Worker entry point."""
    t0 = time.time()
    out, info = denoise_block(k, p)
    return out, info, time.time() - t0


# =============================================================================
# READING AND SORTING THE READOUTS
# =============================================================================
def _flags(mdb):
    try:
        return frozenset(mdb.get_active_flags())
    except Exception:
        return frozenset({"?"})


def _counter(mdb, name):
    try:
        return int(getattr(mdb.mdh.Counter, name))
    except Exception:
        return 0


def classify(flags, harmless):
    """-> (kind or None, reason). kind: 'image' | 'shared' | 'acs' | 'smsref'."""
    hit = flags & UNTOUCHED_FLAGS
    if hit:
        return None, "+".join(sorted(hit))
    odd = flags - KIND_FLAGS - harmless
    if odd:
        return None, "unknown flag " + "+".join(sorted(odd))
    if "SLICE_ACCEL_REFSCAN" in flags:
        return "smsref", ""
    if "PATREFANDIMASCAN" in flags:
        return "shared", ""
    if "PATREFSCAN" in flags:
        return "acs", ""
    return "image", ""


def _hdr_get(hdr, lookups):
    for section, path in lookups:
        try:
            node = hdr[section]
            for q in path:
                node = node[q]
            if node is not None:
                return float(node)
        except Exception:
            continue
    return None


def read_geometry(meas):
    hdr = meas.get("hdr", {}) if isinstance(meas, dict) else {}
    g = dict(
        fov_ro=_hdr_get(hdr, [("MeasYaps", ["sSliceArray", "asSlice", 0, "dReadoutFOV"]), ("Meas", ["ReadFoV"])]),
        fov_pe=_hdr_get(hdr, [("MeasYaps", ["sSliceArray", "asSlice", 0, "dPhaseFOV"]), ("Meas", ["PhaseFoV"])]),
        os=_hdr_get(hdr, [("Meas", ["flReadoutOSFactor"]), ("MeasYaps", ["sKSpace", "flReadoutOSFactor"])]),
        n_pe_full=_hdr_get(hdr, [("MeasYaps", ["sKSpace", "lPhaseEncodingLines"])]),
        dim=_hdr_get(hdr, [("MeasYaps", ["sKSpace", "ucDimension"])]),
    )
    if not g["os"] or g["os"] <= 0:
        g["os"] = 2.0
    g["n_pe_full"] = int(g["n_pe_full"]) if g["n_pe_full"] else None
    return g


def index_file(path, cfg):
    """Parse one .dat and sort the readouts of the chosen measurement.

    Returns dict: multi (for writing), mdb_list (entries are replaced by denoised copies),
    orig (the untouched file-backed readouts; all data are read from these), recs, untouched,
    noise (list of (measurement index, [Cha, N] array)), geom, fh, meas_idx."""
    from twixtools import read_twix
    print(f"  Reading {path.name} ...", flush=True)
    multi = read_twix(str(path), keep_syncdata=True, keep_acqend=True)
    harmless = HARMLESS_FLAGS | set(cfg["EXTRA_HARMLESS_FLAGS"])
    file_size = os.path.getsize(path)

    fh = None
    if cfg["KEEP_FILE_OPEN"]:                          # one shared handle for all data reads
        fh = open(path, "rb")
        for mm in multi:
            for mdb in mm.get("mdb", []):
                if getattr(mdb, "fid", None) is not None:
                    mdb.fid = fh

    def sort_measurement(mdbs):
        recs, untouched, n_trunc = [], Counter(), 0
        for i, mdb in enumerate(mdbs):
            flags = _flags(mdb)
            kind, reason = classify(flags, harmless)
            try:
                nCha, nCol = int(mdb.mdh.UsedChannels), int(mdb.mdh.SamplesInScan)
            except Exception:
                nCha = nCol = 0
            if kind is not None and (nCha == 0 or nCol == 0):
                kind, reason = None, "empty (0 channels or 0 samples)"
            if kind is not None:
                pos = getattr(mdb, "mem_pos", None)
                try:
                    if pos is not None and int(pos) + int(mdb.dma_len) > file_size:
                        kind, reason = None, "runs past the end of the file (truncated)"
                except Exception:
                    pass
            if kind is None:
                untouched[(reason, nCol, nCha)] += 1
                continue
            recs.append(dict(kind=kind, nCol=nCol, nCha=nCha, idx=i, slc=_counter(mdb, "Sli"),
                             lin=_counter(mdb, "Lin"), par=_counter(mdb, "Par"), seg=_counter(mdb, "Seg"),
                             vol=tuple(_counter(mdb, c) for c in VOLUME_COUNTERS),
                             reflect="REFLECT" in flags))
        return recs, untouched

    sorted_meas = [sort_measurement(mm.get("mdb", [])) for mm in multi]
    if cfg["MEAS_INDEX"] is not None:
        meas_idx = int(cfg["MEAS_INDEX"])
    else:
        meas_idx = int(np.argmax([sum(r["kind"] in ("image", "shared") for r in recs)
                                  for recs, _ in sorted_meas]))
    recs, untouched = sorted_meas[meas_idx]
    if not any(r["kind"] in ("image", "shared") for r in recs):
        raise RuntimeError(f"No image readouts found in {path.name}")
    meas = multi[meas_idx]

    noise = []
    for mi, mm in enumerate(multi):
        for mdb in mm.get("mdb", []):
            if "NOISEADJSCAN" in _flags(mdb):
                try:
                    d = np.asarray(mdb.data)
                except Exception:
                    continue
                if d.ndim == 2 and d.size:
                    noise.append((mi, d.astype(np.complex64)))
    print(f"    measurement {meas_idx + 1} of {len(multi)}: {len(recs)} readouts to consider, "
          f"{sum(untouched.values())} never modified", flush=True)
    return dict(path=path, multi=multi, meas_idx=meas_idx, mdb_list=meas["mdb"], orig=list(meas["mdb"]),
                recs=recs, untouched=untouched, noise=noise, geom=read_geometry(meas), fh=fh)


def build_sets(files):
    """Group the readouts into sets: {(kind, nCol, nCha): {slice: [per-file list of records]}}.

    'shared' readouts (ACS lines that are also image lines) are members of both the image set and
    the ACS set with the same samples/channels."""
    sets = defaultdict(lambda: defaultdict(lambda: [[] for _ in files]))
    for t, f in enumerate(files):
        for r in f["recs"]:
            kinds = ("image", "acs") if r["kind"] == "shared" else (r["kind"],)
            for kind in kinds:
                sets[(kind, r["nCol"], r["nCha"])][r["slc"]][t].append(r)
    order = {"image": 0, "acs": 1, "smsref": 2}
    return dict(sorted(((k, dict(sorted(v.items()))) for k, v in sets.items()),
                       key=lambda kv: (order[kv[0][0]], -kv[0][1])))


def plan_slice(kind, per_file, cfg, files):
    """Decide what to denoise for one slice of one set.

    Returns (plan, note). plan = None when the slice is left untouched (note says why), else
    dict(lines, step, vols, items=[(t, list_idx, vol_pos, line_pos, reflect, write)], n_dropped)."""
    nTE = len(per_file)
    if any(len(rs) == 0 for rs in per_file):
        return None, "missing in one of the input files"
    if len({r["par"] for rs in per_file for r in rs}) > 1:
        return None, "3D (partition-encoded) data are not supported"

    slots = [dict() for _ in range(nTE)]               # (vol, lin) -> record
    for t, rs in enumerate(per_file):
        for r in rs:
            key = (r["vol"], r["lin"])
            if key in slots[t]:
                a, b = slots[t][key], r
                ma, mb = files[t]["orig"][a["idx"]], files[t]["orig"][b["idx"]]
                differ = [f"{c} {_counter(ma, c)}/{_counter(mb, c)}"
                          for c in ("Seg", "Par", "Sli") if _counter(ma, c) != _counter(mb, c)]
                fa, fb = sorted(_flags(ma) - _flags(mb)), sorted(_flags(mb) - _flags(ma))
                raise RuntimeError(
                    f"{KIND_LABEL[kind]} slice {r['slc']}: two readouts on line {r['lin']} of volume "
                    f"{dict(zip(VOLUME_COUNTERS, r['vol']))} ({files[t]['path'].name}). They differ in "
                    f"{', '.join(differ) or 'no counter'}; flags only in one: {fa + fb or 'none'}. "
                    f"One slot holds one readout, so this layout is not supported.")
            slots[t][key] = r

    # lines of every volume, per file; the usual line set wins
    lines_of = defaultdict(lambda: [set() for _ in range(nTE)])
    for t in range(nTE):
        for (vol, lin) in slots[t]:
            lines_of[vol][t].add(lin)
    sig = {vol: tuple(frozenset(s) for s in per_t) for vol, per_t in lines_of.items()}
    usable = {vol: s for vol, s in sig.items() if len(set(s)) == 1}
    if not usable:
        return None, "the input files do not share any complete volume"
    ref = Counter(usable.values()).most_common(1)[0][0]
    vols = sorted(vol for vol, s in usable.items() if s == ref)
    n_dropped = len(sig) - len(vols)
    if kind == "image" and cfg["EXCLUDE_REPS"]:
        keep = [v for v in vols if v[0] not in cfg["EXCLUDE_REPS"]]
        n_dropped += len(vols) - len(keep)
        vols = keep
    if not vols:
        return None, "no volume left to denoise"
    lines = sorted(ref[0])
    if len(lines) < 3:
        return None, f"only {len(lines)} line(s)"
    d = np.diff(lines)
    if not np.all(d == d[0]):
        return None, "lines are not on a regular grid"

    shared_writer = cfg["SHARED_ACS_LINES_FROM"]
    vpos = {v: i for i, v in enumerate(vols)}
    lpos = {l: i for i, l in enumerate(lines)}
    items = []
    for t in range(nTE):
        for (vol, lin), r in slots[t].items():
            if vol in vpos:
                write = (r["kind"] != "shared") or (shared_writer == kind)
                items.append((t, r["idx"], vpos[vol], lpos[lin], r["reflect"], write))
    return dict(lines=lines, step=int(d[0]), vols=vols, items=items, n_dropped=n_dropped), ""


def gather(plan, files, nCol, nCha):
    """Read one slice of one set into k [nCol, nLin, nCha, nVol, nTE] (un-reflected)."""
    k = np.zeros((nCol, len(plan["lines"]), nCha, len(plan["vols"]), len(files)), dtype=np.complex64)
    for t, idx, v, l, reflect, _ in plan["items"]:
        d = np.asarray(files[t]["orig"][idx].data)
        if d.shape != (nCha, nCol):
            raise RuntimeError(f"readout {idx} of {files[t]['path'].name} has shape {d.shape}, "
                               f"expected {(nCha, nCol)}")
        k[:, l, :, v, t] = (d[:, ::-1] if reflect else d).T
    return k


def _local_copy(mdb, data):
    """A writable copy of a readout with new data and the original headers."""
    from twixtools.mdb import Mdb_local
    out = Mdb_local(data, mdb.version_is_ve)
    out.mdh = copy.deepcopy(mdb.mdh)
    if mdb.version_is_ve:
        out.channel_hdr = copy.deepcopy(mdb.channel_hdr)
    return out


def scatter(plan, files, k_den, check=None):
    """Write a denoised slice back into copies of its readouts (only those marked for writing).
    With `check` (a dict) nothing is replaced: the data are compared with the originals instead."""
    n = 0
    for t, idx, v, l, reflect, write in plan["items"]:
        slab = k_den[:, l, :, v, t].T
        if reflect:
            slab = slab[:, ::-1]
        orig = files[t]["orig"][idx]
        if check is not None:
            d = np.asarray(orig.data)
            check["max_err"] = max(check["max_err"], float(np.abs(slab - d).max()))
            check["max_abs"] = max(check["max_abs"], float(np.abs(d).max()))
            check["n"] += 1
            continue
        if write:
            files[t]["mdb_list"][idx] = _local_copy(orig, np.ascontiguousarray(slab, dtype=np.complex64))
            n += 1
    return n


# =============================================================================
# NOISE WHITENING
# =============================================================================
def whitening_for(files, nCha, cfg, label):
    """Per-file (W, L) lists for sets with nCha channels, or (None, None)."""
    if not cfg["DO_WHITEN"]:
        return None, None
    Ws, Ls = [], []
    for f in files:
        own = [d for mi, d in f["noise"] if mi == f["meas_idx"] and d.shape[0] == nCha]
        other = [d for mi, d in f["noise"] if mi != f["meas_idx"] and d.shape[0] == nCha]
        use = own if (cfg["NOISE_SOURCE"] == "own" or not other) else own + other
        n = sum(d.shape[1] for d in use)
        if n < 4 * nCha:
            print(f"  {label}: {f['path'].name} has {n} noise samples for {nCha} channels -> NOT whitened "
                  f"(noise will not be equal across coils)")
            return None, None
        W, L = compute_whitening(np.concatenate(use, axis=1), cfg["COV_EPS"])
        msg = (f"  {label}: {f['path'].name}: {n} noise samples "
               f"({len(own)} readout(s) from this measurement, {len(use) - len(own)} from others)")
        if own and len(use) > len(own):
            # do the other measurements' noise scans describe this measurement's noise?
            X = np.concatenate(own, axis=1).astype(np.complex128)
            X = X - X.mean(axis=1, keepdims=True)
            Wd = W.astype(np.complex128)
            C = Wd @ (X @ X.conj().T / max(X.shape[1] - 1, 1)) @ Wd.conj().T
            C = C / (np.trace(C).real / nCha)
            off = C[~np.eye(nCha, dtype=bool)]
            rms, expect = float(np.sqrt(np.mean(np.abs(off) ** 2))), 1.0 / np.sqrt(X.shape[1])
            msg += f"; residual coil correlation of this measurement's noise {rms:.3f} (chance level {expect:.3f})"
            if rms > 2.0 * expect + 0.02:
                msg += ("\n    WARNING: the noise scans of the other measurements do not match this one. "
                        "Consider NOISE_SOURCE = 'own'.")
        print(msg)
        Ws.append(W)
        Ls.append(L)
    return Ws, Ls


# =============================================================================
# MAIN
# =============================================================================
def _fmt(info):
    if not info:
        return ""
    parts = [f"lines={info['nLin']} (every {info['step']})" if info["step"] > 1 else f"lines={info['nLin']}",
             f"vols={info['nVol']}", f"win={info['window']}", info.get("unfold", "")]
    if info.get("phase_sigma_px"):
        parts.append(f"phase sigma(px)={info['phase_sigma_px']}")
    if np.isfinite(info.get("sigma2_median", np.nan)):
        parts.append(f"sigma2={info['sigma2_median']:.2e}")
    return " | ".join(q for q in parts if q)


def _line_text(lines, step):
    return f"{lines[0]}-{lines[-1]}" + (f" step {step}" if step > 1 else "") + f" ({len(lines)})"


def run(settings):
    """Run the pipeline. `settings`: dict of the names in DEFAULTS."""
    t0 = time.time()
    cfg = make_cfg(settings)
    check_mode = bool(cfg["PASS_THROUGH_CHECK"])
    nTE = len(cfg["INPUT_FILES"])
    print("\n=== Raw-data denoising ===")
    for f in cfg["INPUT_FILES"]:
        if not f.exists():
            raise FileNotFoundError(f"Missing: {f}")
        print(f"  {f}")
    wanted = [k for k, on in (("image", cfg["DENOISE_IMAGE"]), ("acs", cfg["DENOISE_ACS"]),
                              ("smsref", cfg["DENOISE_SMS_REF"])) if on or check_mode]

    # ---- output names and disk space, before any work ----
    out_paths = []
    if not check_mode:
        out_dir = Path(cfg["OUTPUT_DIR"])
        os.makedirs(out_dir, exist_ok=True)
        tag = "denoised" + order_tag(cfg) + phase_tag(cfg) if wanted else "copy"
        out_paths = [out_dir / f"{f.stem}_{tag}.dat" for f in cfg["INPUT_FILES"]]
        existing = [str(q) for q in out_paths if q.exists()]
        if existing:
            raise FileExistsError("Output already exists (it is never overwritten): " + ", ".join(existing))
        need = sum(f.stat().st_size for f in cfg["INPUT_FILES"])
        free = shutil.disk_usage(out_dir).free
        print(f"  Output needs about {need / 1024**3:.1f} GB; {free / 1024**3:.1f} GB free in {out_dir}")
        if free < 1.02 * need:
            raise OSError(f"Not enough free space in {out_dir} for the output "
                          f"({need / 1024**3:.1f} GB needed, {free / 1024**3:.1f} GB free).")
    else:
        print("  PASS_THROUGH_CHECK: nothing is denoised and no file is written.")

    # ---- [1] index ----
    print("\n[1/4] Reading and sorting readouts")
    ts = time.time()
    files = [index_file(f, cfg) for f in cfg["INPUT_FILES"]]
    sets = build_sets(files)
    geom = files[0]["geom"]
    timing = {"indexing": time.time() - ts}

    print("  Never modified:")
    for (reason, nCol, nCha), n in sorted(files[0]["untouched"].items(), key=lambda kv: -kv[1]):
        note = "   <-- CHECK: add to EXTRA_HARMLESS_FLAGS if these should be denoised" \
            if reason.startswith("unknown flag") else ""
        print(f"    {n:7d} x  {reason}  [{nCol} samples, {nCha} channels]{note}")

    # ---- [2] plan every slice of every set ----
    print("\n[2/4] Sets")
    jobs = []                                           # (set key, slice, plan)
    for key, slices in sets.items():
        kind, nCol, nCha = key
        label = f"{KIND_LABEL[kind]} [{nCol} samples, {nCha} channels]"
        n_read = sum(len(rs) for per_file in slices.values() for rs in per_file)
        if kind not in wanted:
            print(f"  {label}: {n_read} readouts in {len(slices)} slices - not selected, left untouched")
            continue
        plans, skipped, dropped = {}, Counter(), 0
        for slc, per_file in slices.items():
            if cfg["ONLY_SLICES"] is not None and slc not in cfg["ONLY_SLICES"]:
                continue
            plan, note = plan_slice(kind, per_file, cfg, files)
            if plan is None:
                skipped[note] += 1
                continue
            plans[slc] = plan
            dropped += plan["n_dropped"]
        print(f"  {label}: {n_read} readouts in {len(slices)} slices")
        if plans:
            first = plans[next(iter(plans))]
            layouts = Counter((tuple(q["lines"]), len(q["vols"])) for q in plans.values())
            print(f"    denoising {len(plans)} slice(s); lines {_line_text(first['lines'], first['step'])}, "
                  f"{len(first['vols'])} volume(s)" + (f"  ({len(layouts)} different layouts)" if len(layouts) > 1 else ""))
            n_shared_ro = sum(1 for q in plans.values() for it in q["items"] if not it[5])
            if n_shared_ro:
                print(f"    {n_shared_ro} readouts are shared image/ACS lines: used here, written by the "
                      f"{KIND_LABEL[cfg['SHARED_ACS_LINES_FROM']]} pass")
        if dropped:
            print(f"    NOTE: {dropped} (slice, volume) pairs have a different set of lines (or are in "
                  f"EXCLUDE_REPS): not denoised, written back unchanged")
        for note, n in skipped.items():
            print(f"    NOTE: {n} slice(s) left untouched: {note}")
        if cfg["ONLY_SLICES"] is not None:
            print(f"    ONLY_SLICES: {sorted(plans)}")
        jobs += [(key, slc, plan) for slc, plan in plans.items()]

    # ---- whitening per channel count ----
    print("\n  Noise whitening")
    WL = {}
    for nCha in sorted({key[2] for key, _, _ in jobs}):
        WL[nCha] = whitening_for(files, nCha, cfg, f"{nCha} channels")
    if not cfg["DO_WHITEN"]:
        print("  DO_WHITEN is off: noise is not equalised across coils.")

    if jobs:
        key, slc, plan = max(jobs, key=lambda j: j[0][1] * len(j[2]["lines"]) * j[0][2] * len(j[2]["vols"]))
        mb = key[1] * len(plan["lines"]) * key[2] * len(plan["vols"]) * nTE * 8 / 1024**2
        print(f"  Largest k-space block: {mb:.0f} MB (x ~4-6 while it is denoised, per worker)")

    # ---- [3] denoise ----
    print(f"\n[3/4] {'Round-trip check' if check_mode else 'Denoising'} ({len(jobs)} slice blocks)")
    ts = time.time()
    checks = defaultdict(lambda: dict(max_err=0.0, max_abs=0.0, n=0))
    n_written = Counter()

    def params(key, plan):
        W, L = WL.get(key[2], (None, None))
        return dict(cfg=cfg, kind=key[0], step=plan["step"], geom=geom, W=W, L=L, identity=check_mode,
                    n_pe_full=geom.get("n_pe_full") if key[0] == "image" else None)

    def finish(key, slc, plan, out, info, secs, done):
        if check_mode:
            scatter(plan, files, out, check=checks[key])
            n = len(plan["items"])
        else:
            n = scatter(plan, files, out)
            n_written[key] += n
        print(f"  {KIND_LABEL[key[0]]:7s} slice {slc:3d}: {n:5d} readouts, {secs:6.1f}s  [{done}/{len(jobs)}]"
              f"  {_fmt(info)}", flush=True)

    n_workers = min(cfg["N_WORKERS"], max(len(jobs), 1))
    if n_workers <= 1:
        for i, (key, slc, plan) in enumerate(jobs):
            out, info, secs = _job(gather(plan, files, key[1], key[2]), params(key, plan))
            finish(key, slc, plan, out, info, secs, i + 1)
            del out
    else:
        for var in _BLAS_ENV_VARS:                      # inherited by the worker processes
            os.environ[var] = str(cfg["BLAS_THREADS_PER_WORKER"])
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        print(f"  {n_workers} worker processes; slices finish out of order", flush=True)
        todo, pending, done = list(jobs), {}, 0
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=multiprocessing.get_context("spawn")) as ex:
            while todo or pending:
                while todo and len(pending) < n_workers + 1:
                    key, slc, plan = todo.pop(0)
                    k = gather(plan, files, key[1], key[2])
                    pending[ex.submit(_job, k, params(key, plan))] = (key, slc, plan)
                    del k
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    key, slc, plan = pending.pop(fut)
                    out, info, secs = fut.result()
                    done += 1
                    finish(key, slc, plan, out, info, secs, done)
                    del out
    timing["round trip" if check_mode else "denoising"] = time.time() - ts

    # ---- [4] write / report ----
    ok = True
    if check_mode:
        print("\n[4/4] Round-trip check result (gather -> IFFT -> whiten -> ... -> FFT -> write-back layout)")
        for key, c in checks.items():
            rel = c["max_err"] / c["max_abs"] if c["max_abs"] > 0 else float("nan")
            good = rel < 1e-5
            ok &= good
            print(f"  {KIND_LABEL[key[0]]} [{key[1]} samples, {key[2]} channels]: {c['n']} readouts compared, "
                  f"largest difference {c['max_err']:.2e} = {rel:.1e} of the largest sample  "
                  f"{'OK' if good else 'FAILED'}")
        own = [d for mi, d in files[0]["noise"] if mi == files[0]["meas_idx"]]
        if own:
            print(f"  (for scale: noise sd of this measurement's noise scan = "
                  f"{float(np.sqrt(np.mean(np.abs(np.concatenate(own, axis=1)) ** 2) / 2)):.2e} per real/imag part)")
        print("  " + ("PASS: every selected readout survives the round trip." if ok and checks
                      else "FAILED - do not use the denoised output before this is understood."))
    else:
        print("\n[4/4] Writing")
        ts = time.time()
        from twixtools import write_twix
        for key, n in n_written.items():
            print(f"  {KIND_LABEL[key[0]]} [{key[1]} samples, {key[2]} channels]: {n} readouts replaced")
        for f, out_path in zip(files, out_paths):
            write_twix(f["multi"], str(out_path))
            print(f"  {out_path}")
        timing["writing"] = time.time() - ts
    for f in files:
        if f.get("fh") is not None:
            f["fh"].close()

    total = time.time() - t0
    print("\nTiming: " + " | ".join(f"{k} {v:.1f}s" for k, v in timing.items())
          + f" | total {total:.1f}s")
    return ok
