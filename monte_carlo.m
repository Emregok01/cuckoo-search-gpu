% Reliability check: 100 independent runs with 50 nests and 100 iterations.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'src'));
runs = 100;
cost = zeros(runs, 1);
for r = 1:runs
    rng(r);
    [~, cost(r)] = cuckoo_search(@gauss19, [-6 -6], [6 6]);
end

% Reference minimum: fine grid followed by a local search
[gx, gy] = meshgrid(linspace(-6, 6, 2001));
P = [gx(:) gy(:)];
[~, k] = min(gauss19(P));
[xref, fref] = fminsearch(@(x) gauss19(x), P(k, :), ...
    optimset('TolX', 1e-10, 'TolFun', 1e-12));

T = table(runs, min(cost), max(cost), mean(cost), std(cost), fref, ...
    mean(cost - fref < 0.05), 'VariableNames', ...
    {'runs', 'best', 'worst', 'mean', 'std', 'reference', 'share_within_0_05'});
disp(T);
fprintf('Reference minimum at (%.4f, %.4f)\n', xref);
writetable(T, fullfile(root, 'results', 'monte_carlo.csv'));
