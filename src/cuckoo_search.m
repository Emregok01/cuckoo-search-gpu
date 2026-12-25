function [best, fbest, history] = cuckoo_search(fobj, lb, ub, opts)
%CUCKOO_SEARCH Vectorized Cuckoo Search that runs on the CPU or the GPU.
%   [best, fbest, history] = CUCKOO_SEARCH(fobj, lb, ub, Name=Value)
%   minimizes fobj inside the box [lb, ub]. fobj takes an N-by-D matrix (one
%   candidate per row) and returns an N-by-1 vector of costs.
%
%   Options
%     Nests       population size                       (default 50)
%     Iterations  number of iterations                  (default 100)
%     Pa          probability of abandoning a nest      (default 0.25)
%     StepScale   scale of the Levy step                (default 0.1)
%     UseGPU      keep the population on the GPU        (default false)
%     OnIteration callback fcn(iter, X, best, fbest)    (default none)

arguments
    fobj (1,1) function_handle
    lb (1,:) double
    ub (1,:) double
    opts.Nests (1,1) double {mustBeInteger, mustBePositive} = 50
    opts.Iterations (1,1) double {mustBeInteger, mustBePositive} = 100
    opts.Pa (1,1) double {mustBeInRange(opts.Pa, 0, 1)} = 0.25
    opts.StepScale (1,1) double {mustBePositive} = 0.1
    opts.UseGPU (1,1) logical = false
    opts.OnIteration = []
end

n = opts.Nests;
d = numel(lb);
if opts.UseGPU
    proto = gpuArray(0);    % random numbers are created directly on the GPU
else
    proto = 0;
end

% Mantegna's algorithm for Levy-distributed steps
beta  = 1.5;
sigma = (gamma(1 + beta) * sin(pi * beta / 2) / ...
        (gamma((1 + beta) / 2) * beta * 2^((beta - 1) / 2)))^(1 / beta);

X = lb + (ub - lb) .* rand(n, d, 'like', proto);
f = fobj(X);
[fbest, i] = min(f);
best = X(i, :);
history = zeros(opts.Iterations, 1, 'like', proto);

for iter = 1:opts.Iterations
    % 1) Levy flights relative to the current best nest
    u = sigma * randn(n, d, 'like', proto);
    v = randn(n, d, 'like', proto);
    step = u ./ abs(v).^(1 / beta);
    Xnew = X + opts.StepScale * step .* (X - best) .* randn(n, d, 'like', proto);
    [X, f] = keep_better(X, f, Xnew, fobj, lb, ub);

    % 2) Abandon a fraction Pa of the nests: move along random differences
    abandon = rand(n, 1, 'like', proto) < opts.Pa;
    p1 = shuffle(n, proto);
    p2 = shuffle(n, proto);
    Xnew = X + abandon .* rand(n, d, 'like', proto) .* (X(p1, :) - X(p2, :));
    [X, f] = keep_better(X, f, Xnew, fobj, lb, ub);

    % 3) Update the best nest. Selection is greedy, so min(f) never increases.
    [fbest, i] = min(f);
    best = X(i, :);
    history(iter) = fbest;

    if ~isempty(opts.OnIteration)
        opts.OnIteration(iter, gather(X), gather(best), gather(fbest));
    end
end

best = gather(best);
fbest = gather(fbest);
history = gather(history);
end

function [X, f] = keep_better(X, f, Xnew, fobj, lb, ub)
Xnew = max(min(Xnew, ub), lb);
fnew = fobj(Xnew);
better = fnew < f;
X = X + better .* (Xnew - X);   % masked update, no indexing
f = min(f, fnew);
end

function p = shuffle(n, proto)
if isgpuarray(proto)
    [~, p] = sort(rand(n, 1, 'like', proto));   % stays on the GPU
else
    p = randperm(n);                            % faster than sorting on the CPU
end
end
