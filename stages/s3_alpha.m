function A = s3_alpha(P, D, G)
%S3_ALPHA Stage 3 — joint stress alpha computed by the Simulink model (paper eq.1-4).
%   A = s3_alpha(P, D, G)   (D from s1, G from s2; loaded from results/ when omitted)
%   The whole dataset is replayed through simulink/ur3_joint_stress.slx as one
%   run (1 s per sample). Each cycle's first sample has no predecessor in
%   the same cycle and is set to NaN, so cycles never mix.
%   Per cycle, alpha = max over the cycle (eq.1; topK = 1). tau_k is not public,
%   so alpha is multiplied by one global factor that puts the healthy median
%   on the paper's healthy median (0.53).
%   Four model runs (target knn/ols x temperature term fitted/neutral) feed
%   the sensitivity analysis of s4.
%   Saves results/alpha_per_cycle.mat/.csv and s3_* figures.

if nargin < 1, P = ur3_params(); end
if nargin < 2, D = load(fullfile(P.paths.results, 'ur3_clean.mat')); end
if nargin < 3, G = load(fullfile(P.paths.results, 'target_current.mat')); end
data = D.data;
cs = D.cycleSummary;
mdl = 'ur3_joint_stress';
mdlFile = fullfile(P.paths.root, 'simulink', [mdl '.slx']);
if ~isfile(mdlFile), build_ur3_model(); end
load_system(mdlFile);
cleanup = onCleanup(@() close_system(mdl, 0));

firstRow = [true; diff(data.cycle) ~= 0];
targets = struct('knn', G.Y_knn, 'ols', G.Y_ols);
temps = struct('fitted', G.frictionC, 'neutral', []);
variants = struct('target', {}, 'temperatureTerm', {}, 'series', {}, 's', {}, 'value', {});
tic;
for tName = ["knn", "ols"]
    for fName = ["fitted", "neutral"]
        [a, s] = simulate(mdl, P, data, targets.(tName), temps.(fName), firstRow);
        v = struct('target', tName, 'temperatureTerm', fName, 'series', a, 's', s);
        for k = P.topK
            v.value.("top" + k) = per_cycle(a, data.cycle, cs.cycle, k);
        end
        variants(end+1) = v; %#ok<AGROW>
    end
end
simSeconds = toc;

main = variants([variants.target] == G.targetMethod & [variants.temperatureTerm] == "fitted");
alphaRaw = struct('series', main.series, 's', main.s, 'cycle', cs.cycle, 'value', main.value.top1, 'topK', 1);
isH = cs.group == "H";
alphaScale = P.paperH.median / median(alphaRaw.value(isH, :), 'all');
alphaCycle = alphaRaw.value * alphaScale;
alphaSeries = alphaRaw.series * alphaScale;
alphaTable = [cs(:, {'cycle', 'session', 'group'}), ...
    array2table(alphaCycle, 'VariableNames', strcat("alpha_", P.jointNames))];
fprintf('s3: Simulink, %d model runs x %d samples in %.1f s | alpha scale to paper = %.3f\n', ...
    numel(variants), height(data), simSeconds, alphaScale);

A = struct('alphaRaw', alphaRaw, 'alphaScale', alphaScale, 'alphaCycle', alphaCycle, ...
    'alphaSeries', alphaSeries, 'alphaTable', alphaTable, 'variants', rmfield(variants, {'series', 's'}), ...
    'simSeconds', simSeconds);
save(fullfile(P.paths.results, 'alpha_per_cycle.mat'), '-struct', 'A');
writetable(alphaTable, fullfile(P.paths.results, 'alpha_per_cycle.csv'));

for j = [2 5]
    plot_alpha_example(data, G.Y, alphaRaw, alphaScale, cs, j, P);
end
open_system(mdl);
print(['-s' mdl], '-dpng', '-r150', fullfile(P.paths.figures, 's3_simulink_model.png'));
end

%% ------------------------------------------------------------ simulation
function [alpha, s] = simulate(mdl, P, data, Y, frictionC, firstRow)
n = height(data);
tv = (0:n - 1)';
sp = build_ur3_model('params', P, frictionC, 1);
sp.stopTime = n - 1;
in = Simulink.SimulationInput(mdl).setModelParameter('InitFcn', '');   % inputs given here
in = in.setVariable('sp', sp);
in = in.setVariable('x_in', [tv, data{:, P.cols(data, 'Current')}]);
in = in.setVariable('y_in', [tv, Y]);
in = in.setVariable('v_in', [tv, data{:, P.cols(data, 'Speed')}]);
in = in.setVariable('t_in', [tv, data{:, P.cols(data, 'Temperature')}]);
out = sim(in, 'ShowProgress', 'off');
alpha = out.alpha_sim;
s = out.s_sim;
assert(size(alpha, 1) == n, 's3:length', 'Simulink returned %d rows for %d samples.', size(alpha, 1), n);
alpha(firstRow, :) = NaN;          % no predecessor inside the cycle
end

function value = per_cycle(alpha, cyc, ids, topK)
% Mean of the topK largest alpha_i of each cycle (topK = 1: eq.1 max).
value = NaN(numel(ids), size(alpha, 2));
for k = 1:numel(ids)
    a = alpha(cyc == ids(k), :);
    a = sort(a(~any(isnan(a), 2), :), 1, 'descend');
    value(k, :) = mean(a(1:min(topK, size(a, 1)), :), 1);
end
end

%% ---------------------------------------------------------------- figure
function plot_alpha_example(T, Y, A, alphaScale, cs, joint, P)
cH  = cs.cycle(find(cs.group == "H"  & cs.session == 2, 1));
cPS = cs.cycle(find(cs.group == "PS" & cs.session == 2, 1));
x = T{:, "Current_J" + (joint - 1)};
f = figure('Visible', 'off', 'Position', [0 0 1300 800]);
tl = tiledlayout(f, 3, 2, 'TileSpacing', 'compact', 'TileIndexing', 'columnmajor');
cyc = [cH, cPS];
names = ["healthy (H)", "protective stop (PS)"];
for k = 1:2
    idx = find(T.cycle == cyc(k));
    ps = T.Robot_ProtectiveStop(idx);
    ax = nexttile(tl);
    plot(ax, x(idx), 'k.-', 'DisplayName', 'actual x'); hold(ax, 'on');
    plot(ax, Y(idx, joint), 'b--', 'DisplayName', 'target y (estimated)');
    if any(ps), xline(ax, find(ps), 'r:', 'HandleVisibility', 'off'); end
    grid(ax, 'on'); ylabel(ax, 'current [A]'); legend(ax, 'Location', 'best');
    title(ax, sprintf('cycle %d — %s — %s', cyc(k), names(k), P.jointNames{joint}));
    ax = nexttile(tl);
    plot(ax, A.s(idx, joint) * alphaScale, 'm.-'); grid(ax, 'on');
    if any(ps), xline(ax, find(ps), 'r:'); end
    ylabel(ax, '\epsilon\omega\phi\tau_k/\tau_{max} (scaled)');
    ax = nexttile(tl);
    a = A.series(idx, joint) * alphaScale;
    stem(ax, a, 'filled', 'MarkerSize', 3); hold(ax, 'on'); grid(ax, 'on');
    yline(ax, P.Omega, 'Color', [0.9 0.6 0], 'LineWidth', 1.2, 'Label', '\Omega = 1.03');
    yline(ax, P.O, 'r', 'LineWidth', 1.2, 'Label', 'O = 8.87');
    if any(ps), xline(ax, find(ps), 'r:'); end
    [m, im] = max(a);
    plot(ax, im, m, 'ro', 'MarkerSize', 10, 'LineWidth', 1.5);
    ylabel(ax, '\alpha_i (scaled)'); xlabel(ax, 'sample in cycle');
end
title(tl, sprintf('Joint stress from the Simulink model (eq.2-4), %s; red circle = eq.(1) max, red dotted = ProtectiveStop', ...
    P.jointNames{joint}));
exportgraphics(f, fullfile(P.paths.figures, sprintf('s3_alpha_example_%s.png', P.jointNames{joint})), 'Resolution', 120);
close(f);
end
