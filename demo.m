%% demo.m  --  NB-pTV image restoration under negative binomial (NB) noise
%
% Demonstrates the NB-pTV method (SPIRAL-TAP with lp total variation) on the
% cameraman image: the image is blurred and corrupted by overdispersed
% (negative binomial) photon-limited noise, then restored by NB-pTV.
%
% Reference:
%   Y. Lu and R. F. Marcia, "Sparse Signal Reconstruction for Overdispersed
%   Low-Photon Count Biomedical Imaging Using lp Total Variation," ISBI 2024.
%
% Requirements: MATLAB, Image Processing Toolbox, Statistics & ML Toolbox,
%               Wavelet Toolbox (wavedec2/waverec2, used by SPIRAL-TAP).

close all; clear; clc;
rng('default'); rng(42);                       % reproducibility

%% 1) Load image and scale to a low-photon peak
peak = 80;                                      % maximum photon count
I = double(im2gray(imread('cameraman.tif')));   % built-in 256x256 image
Q = max(I(:)) / peak;                           % map to original intensity range
I = I / Q;                                       % ground truth on [0, peak]
I(I == 0) = min(I(I > 0));                        % avoid exact zeros (NB log-likelihood)

%% 2) Degrade: blur, then add negative binomial noise
A = fspecial('gaussian', [10 10], 2);            % blur kernel (use A = 1 for pure denoising)
r = 10;                                          % NB dispersion (smaller r = more overdispersion)

I_blurry = imfilter(I, A, 'circular');
p_nb = r ./ (I_blurry + r);                       % NB success probability per pixel
u0 = double(nbinrnd(r, p_nb));                     % noisy photon-count observation
u0 = u0 / max(u0(:));                             % normalize the input

noisy_psnr = psnr(u0*Q, I*Q, 255);
noisy_ssim = ssim(uint8(u0*Q), uint8(I*Q));

%% 3) Reconstruct with NB-pTV
tau = 1e-3;      % regularization strength (tune over ~[1e-6, 1e-2])
p   = 0.5;       % lp-TV order in (0,1]; p<1 is fractional (nonconvex) TV

f = NB_pTV_SPIRAL(u0, A, tau, r, p);
f = mat2gray(f) * peak;                           % rescale for display/metrics

rec_psnr = psnr(f*Q, I*Q, 255);
rec_ssim = ssim(uint8(f*Q), uint8(I*Q));

fprintf('Noisy  : PSNR = %.2f dB, SSIM = %.3f\n', noisy_psnr, noisy_ssim);
fprintf('NB-pTV : PSNR = %.2f dB, SSIM = %.3f\n', rec_psnr,  rec_ssim);

%% 4) Display
figure('Position', [100 100 1150 400]);
subplot(1,3,1); imagesc(I);  axis image off; colormap gray; title('Ground truth');
subplot(1,3,2); imagesc(u0); axis image off; colormap gray;
    title(sprintf('Noisy (NB, r=%d)\nPSNR %.2f / SSIM %.2f', r, noisy_psnr, noisy_ssim));
subplot(1,3,3); imagesc(f);  axis image off; colormap gray;
    title(sprintf('NB-pTV (p=%.1f)\nPSNR %.2f / SSIM %.2f', p, rec_psnr, rec_ssim));
