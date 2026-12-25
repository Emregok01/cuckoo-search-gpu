% CPU vs GPU timing of the same function for several population sizes.
% Each time is the median of 5 runs after one untimed warm-up run.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'src'));
gpu = gpuDevice();
nests = [1e3; 1e4; 1e5; 5e5];
iterations = 100;
repeats = 5;
cpu_s = zeros(size(nests));
gpu_s = zeros(size(nests));

for k = 1:numel(nests)
    cpu_s(k) = time_run(nests(k), iterations, repeats, false, gpu);
    gpu_s(k) = time_run(nests(k), iterations, repeats, true, gpu);
    fprintf('%7d nests: CPU %.3f s, GPU %.3f s\n', nests(k), cpu_s(k), gpu_s(k));
end
speedup = cpu_s ./ gpu_s;
T = table(nests, cpu_s, gpu_s, speedup);
disp(gpu.Name); disp(T);
writetable(T, fullfile(root, 'results', 'benchmark.csv'));

function t = time_run(n, iterations, repeats, useGPU, gpu)
run = @() cuckoo_search(@gauss19, [-6 -6], [6 6], ...
    Nests=n, Iterations=iterations, UseGPU=useGPU);
run();
s = zeros(repeats, 1);
for r = 1:repeats
    if useGPU, wait(gpu); end
    tic; run();
    if useGPU, wait(gpu); end
    s(r) = toc;
end
t = median(s);
end
