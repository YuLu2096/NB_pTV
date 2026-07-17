function out=ptv(X, p, type)
%This function computes the total variation of an input image X
%
% INPUT
%
% X............................. An image
% type .................... Type of total variation function. Either 'iso'
%                                  (isotropic) or 'l1' (nonisotropic)
% 
% OUTPUT
% out ....................... The total variation of X.
[m,n]=size(X);
P=Ltrans(X);
eps = 1e-4;

alpha = abs(P{1} + eps).^(p-1);
beta = abs(P{2} + eps).^(p-1);

switch type
    case 'iso'
        out1 = sum(sum(sqrt((alpha(:, 1:n-1) .* P{1}(:, 1:n-1)).^2 + (beta(1:m-1, :) .* P{2}(1:m-1, :)).^2)));
        out2 = sum(alpha(:,end) .* P{1}(:,end)) + sum(beta(end,:) .* P{2}(end, :));
        out= out1 + out2;
    case 'aniso' %l1
        out=sum(sum(alpha .* abs(P{1})))+sum(sum(beta .* abs(P{2})));
    otherwise
        error('Invalid total variation type. Should be either "iso" or "aniso"');
end