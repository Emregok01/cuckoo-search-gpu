% Animated run on the 19-Gaussian test function. Set useGPU = true for CUDA.
addpath(fullfile(fileparts(mfilename('fullpath')), 'src'));
rng(1);
useGPU = false;
lb = [-6 -6];
ub = [6 6];

[gx, gy] = meshgrid(linspace(lb(1), ub(1), 250));
gz = reshape(gauss19([gx(:) gy(:)]), size(gx));

figure('Color', 'w', 'Position', [100 100 760 620]);
contourf(gx, gy, gz, 50, 'LineStyle', 'none');
colormap(parula); colorbar; axis equal tight; hold on;
xlabel('x_1'); ylabel('x_2');
hN = scatter(nan, nan, 30, 'w', 'filled', 'MarkerEdgeColor', 'k');
hB = scatter(nan, nan, 200, 'r', 'p', 'filled', 'MarkerEdgeColor', 'k');

draw = @(it, X, b, fb) update(hN, hB, it, X, b, fb);
[best, fbest] = cuckoo_search(@gauss19, lb, ub, Nests=50, ...
    Iterations=100, UseGPU=useGPU, OnIteration=draw);
fprintf('Best point (%.4f, %.4f), cost %.6f\n', best, fbest);

function update(hN, hB, it, X, b, fb)
set(hN, 'XData', X(:, 1), 'YData', X(:, 2));
set(hB, 'XData', b(1), 'YData', b(2));
title(sprintf('Iteration %d, best cost %.4f', it, fb));
drawnow;
end
