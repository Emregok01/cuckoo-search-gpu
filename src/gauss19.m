function z = gauss19(X)
%GAUSS19 Multimodal 2-D test function: a sum of 19 Gaussian terms.
%   z = GAUSS19(X) evaluates each row of the N-by-2 matrix X and returns an
%   N-by-1 vector. X can be a regular array or a gpuArray.

A   = [1.966 2.511 6.16 4.733 3.517 8.308 5.853 5.497 9.172 2.858 ...
       -7.572 -7.537 -3.804 -5.678 -0.759 -0.54 -5.308 -7.792 -9.34];
mu1 = [4.06 -4.02 4.65 -0.15 4.16 -4.64 2.58 -3.29 -4.54 -1.83 ...
       -1.18 -0.10 2.55 -3.37 -1.6 -2.45 4.6 -2.43 -2.56];
mu2 = [-3.73 -2.22 -3.42 3 2.92 3.49 2.43 2.06 -4.029 4.5 ...
       2.6 -0.54 -2.24 -3.81 0.85 0.06 0.47 3.41 4.29];
c   = [1.84 1.14 1.94 0.37 1.92 1.87 0.85 0.16 1.66 0.17 ...
       1.61 1.33 1.39 1.05 0.53 1.43 0.36 0.58 0.76];

x1 = X(:, 1);
x2 = X(:, 2);
z = zeros(size(x1), 'like', X);
for k = 1:numel(A)
    z = z + A(k) * exp(-c(k) * ((x1 - mu1(k)).^2 + (x2 - mu2(k)).^2));
end
end
