# NB-pTV: Image Restoration under Negative Binomial Noise via lp Total Variation

MATLAB code for **NB-pTV**, a variational method for deblurring/denoising images
corrupted by **overdispersed (negative binomial) photon-limited noise**, solved with
the **SPIRAL-TAP** framework using an **lp total variation** (`0 < p <= 1`) regularizer.

The model solves

```
min_f  < (r + g) log(r + Af) - g log(Af),  1 >  +  tau * TV_p(f)      s.t.  f >= 0
```

where the first term is the **negative binomial (NB)** negative log-likelihood and
`TV_p` is the (nonconvex) `lp`-total-variation quasi-seminorm. SPIRAL-TAP forms a
separable quadratic surrogate of the NB log-likelihood at each iteration (via a
Barzilai–Borwein Hessian approximation) and solves the resulting TV-denoising
subproblem by fast gradient projection; the `lp`-TV term is handled by iterative
reweighting into a weighted `l1`-TV problem. The Poisson model is recovered as
`r -> inf` (use a large `r`, e.g. `r = 1000`).

## Quick start

```matlab
demo
```

`demo.m` loads the built-in `cameraman` image, blurs it, adds negative binomial noise
(`r = 10`), reconstructs it with NB-pTV, and displays ground truth / noisy / restored
with PSNR and SSIM.

## Files

| File | Description |
|------|-------------|
| `demo.m` | Runnable demo on the cameraman image |
| `NB_pTV_SPIRAL.m` | NB-pTV wrapper (sets up operators and calls SPIRAL-TAP) |
| `SPIRALTAP.m` | SPIRAL-TAP solver core |
| `denoise_bound.m` | Bound-constrained TV-denoising subproblem (fast gradient projection) |
| `Lforward.m`, `Ltrans.m` | Discrete gradient operator and its transpose |
| `ptv.m` | `lp`-total-variation objective |
| `tlv.m` | Total-variation objective (`l1`/iso) |

## Solver API

```matlab
f_rec = NB_pTV_SPIRAL(g, A_kernel, tau, r, p);
```

| Argument | Meaning |
|----------|---------|
| `g`        | noisy observation (matrix) |
| `A_kernel` | blur kernel / PSF (use `A = 1` for pure denoising) |
| `tau`      | regularization strength (tune over ~`[1e-6, 1e-2]`) |
| `r`        | NB dispersion (smaller = more overdispersion; large -> Poisson) |
| `p`        | `lp`-TV order in `(0, 1]` (`p < 1` is fractional/nonconvex TV) |

Internally SPIRAL-TAP runs with `miniter = 30`, `maxiter = 100`, monotone updates,
and the initialization `finit ∝ A'g`.

## Requirements

- MATLAB
- Image Processing Toolbox (`fspecial`, `imfilter`, `psnr`, `ssim`, `cameraman.tif`)
- Statistics and Machine Learning Toolbox (`nbinrnd`)
- Wavelet Toolbox (`wavedec2`, `waverec2`, used by SPIRAL-TAP internals)

## Citation

If you use this code, please cite:

> Y. Lu and R. F. Marcia, "Sparse Signal Reconstruction for Overdispersed
> Low-Photon Count Biomedical Imaging Using lp Total Variation," *IEEE
> International Symposium on Biomedical Imaging (ISBI)*, 2024.
