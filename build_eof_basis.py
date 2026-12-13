#!/usr/bin/env python3
"""
build_eof_basis.py — Extract wavelength-mapped 3-band ACOS Empirical Orthogonal
Functions (K_EOF = 3 per band) via SVD from a single training orbit residual dump
(e.g., out/res_train_57646.bin) -> cache/co2_eof_v1.bin.

All other orbits/datasets (Africa->Europe 57642, Lamont TG 58345, Park Falls TG,
and OCO-3 ISS Los Angeles SAM 29674) remain 100% strictly OUT-OF-SAMPLE!
"""
import struct
import sys
import numpy as np

EOF_MAGIC = 0x434F3245  # "CO2E"
K_EOF = 3


def main():
    res_path = sys.argv[1] if len(sys.argv) > 1 else "out/res_train_57646.bin"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "cache/co2_eof_v1.bin"

    with open(res_path, "rb") as f:
        magic, N, nb, nch = struct.unpack("<4I", f.read(16))
        assert magic == 0x434F3252 and nb == 3 and nch == 1016
        wl_chan = np.frombuffer(f.read(3 * 8 * nch * 8), dtype=np.float64).reshape(3, 8, nch)
        fp_idx = np.frombuffer(f.read(N * 4), dtype=np.int32)
        res = np.frombuffer(f.read(N * 3 * nch * 4), dtype=np.float32).reshape(N, 3, nch)

    print(f"[EOF-BUILD] Loaded {N} training residual spectra from {res_path}")
    # Build common high-resolution wavelength grid per band so EOFs transfer cleanly across footprints & OCO-2/OCO-3!
    wl_grids = []
    eof_vecs = []
    for b, bname in [(0, "O2A"), (1, "WCO2"), (2, "SCO2")]:
        wmin = float(wl_chan[b, :, 28].max())
        wmax = float(wl_chan[b, :, 988].min())
        nw = 1024
        wg = np.linspace(wmin, wmax, nw, dtype=np.float64)
        # Regrid each sounding's residual onto common wavelength grid wg
        M = np.zeros((N, nw), dtype=np.float64)
        valid_row = np.zeros(N, dtype=bool)
        for i in range(N):
            r = res[i, b]
            rms = np.sqrt(np.mean(r[40:970] ** 2))
            if not np.isfinite(rms) or rms > 0.03 or rms < 1e-6:
                continue
            fp = int(fp_idx[i])
            M[i] = np.interp(wg, wl_chan[b, fp], r, left=0.0, right=0.0)
            valid_row[i] = True
        M = M[valid_row]
        # Zero out noisy edges
        M[:, :12] = 0.0
        M[:, -12:] = 0.0
        # Compute top K_EOF uncentered SVD modes (captures both mean systematic line-mixing bias & airmass/T mode!)
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        # Scale each EOF vector so unit amplitude x_eof = 1.0 corresponds to 1-sigma typical residual!
        scales = S[:K_EOF] / np.sqrt(M.shape[0])
        vecs = (Vt[:K_EOF] * scales[:, None]).astype(np.float32)
        var_exp = 100.0 * np.sum(S[:K_EOF] ** 2) / max(np.sum(S ** 2), 1e-18)
        rms_raw = 100.0 * np.sqrt(np.mean(M ** 2))
        M_proj = M - (U[:, :K_EOF] * S[:K_EOF]) @ Vt[:K_EOF]
        rms_after = 100.0 * np.sqrt(np.mean(M_proj ** 2))
        print(f"  Band {b} ({bname:4s}): N_ok={M.shape[0]} | top-{K_EOF} EOFs explain {var_exp:.1f}% variance | RMS {rms_raw:.3f}% -> {rms_after:.3f}%")
        wl_grids.append(wg)
        eof_vecs.append(vecs)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<8I", EOF_MAGIC, 1, K_EOF, len(wl_grids[0]), len(wl_grids[1]), len(wl_grids[2]), 0, 0))
        for b in range(3):
            wl_grids[b].tofile(f)
            eof_vecs[b].tofile(f)
    print(f"[EOF-BUILD] Saved {out_path} ({(8*4 + 3*(1024*8 + K_EOF*1024*4))/1024:.1f} KB)")


if __name__ == "__main__":
    main()
