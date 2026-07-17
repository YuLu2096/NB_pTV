function [f_rec] = NB_pTV_SPIRAL(g, A_kernel, tau, r, p)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% NB-pTV reconstruction using SPIRAL-TAP framework.
% Solves: min F(f) + tau * TV_p(f)  s.t. f >= 0
% where F(f) = sum (r+g_i)log(r+(Af)_i) - g_i log((Af)_i)
% is the NB negative log-likelihood and TV_p is the lp-TV quasi-seminorm.
%
% Based on: Lu & Marcia, "Sparse Signal Reconstruction for Overdispersed
% Low-Photon Count Biomedical Imaging Using lp Total Variation", ISBI 2024.
%
% Input:
%   g: noisy observed image (2D matrix)
%   A_kernel: blur kernel (PSF)
%   tau: regularization parameter
%   r: NB dispersion parameter (use r=1000 for Poisson-like)
%   p: TV order (0 < p <= 1, e.g. 0.5 for fractional TV)
%
% Output:
%   f_rec: reconstructed image
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    % Define forward and adjoint operators via convolution
    A  = @(x) imfilter(x, A_kernel, 'circular');
    AT = @(x) imfilter(x, A_kernel, 'circular');

    % Wavelet setup (needed by SPIRALTAP internals)
    wav = 'db2';
    [~, S] = wavedec2(g, 2, wav);
    WT = @(x) wavedec2(x, 2, wav);
    W  = @(x) waverec2(x, S, wav);

    % Initialization: rescaled AT(y)
    ATy = AT(g);
    ATones = AT(ones(size(g)));
    finit = (sum(g(:)) * numel(ATy)) / (sum(ATy(:)) * sum(ATones(:))) .* ATy;
    finit = min(finit, 100000);
    finit = max(finit, 0);

    % SPIRAL-TAP parameters
    miniter   = 30;
    maxiter   = 100;
    stopcriterion = 3;

    % Run SPIRAL-TAP with p-TV penalty and NB likelihood
    % Signature: SPIRALTAP(p, k, y, A, tau, ...)
    % p = p-TV order, k = NB dispersion parameter r
    [f_rec, ~, ~, ~] = SPIRALTAP(p, r, g, A, tau, ...
        'penalty', 'p-tv', ...
        'AT', AT, ...
        'W', W, ...
        'WT', WT, ...
        'maxiter', maxiter, ...
        'Initialization', finit, ...
        'miniter', miniter, ...
        'stopcriterion', stopcriterion, ...
        'monotone', 1, ...
        'saveobjective', 1, ...
        'savereconerror', 0, ...
        'savecputime', 1, ...
        'savesolutionpath', 0, ...
        'verbose', 0);

    % Ensure nonnegative
    f_rec = max(f_rec, 0);
end
