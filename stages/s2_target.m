function G = s2_target(P, D)
%S2_TARGET Stage 2 — estimate the target current y and the temperature term of omega.
%   G = s2_target(P, D)   (D from s1_data; loaded from results/ when omitted)
%   The dataset has no controller target current, so y is learnt from the
%   healthy (H) cycles and compared on held-out cycles:
%     knn : motion template — median current of the k most similar healthy
%           samples in motion space [v(t-1) v(t) v(t+1)]/vMax, never from the
%           sample's own cycle; k chosen by leave-cycle-out RMSE.
%     ols : per-joint linear regression on the same features + sign(v_j) + T_j,
%           10-fold cross-validation by cycle.
%   The method with the lower RMSE on H becomes y. The temperature term of
%   eq.(3), g(t) = (c1 exp(c0) + c3 exp(c2 t))^2, is then fitted so that
%   epsilon * g no longer depends on temperature.
%   Saves results/target_current.mat, results/target_metrics.csv, s2_* figures.

if nargin < 1, P = ur3_params(); end
if nargin < 2, D = load(fullfile(P.paths.results, 'ur3_clean.mat')); end
data = D.data;
cs = D.cycleSummary;
[~, loc] = ismember(data.cycle, cs.cycle);
rowGroup = cs.group(loc);
isHealthy = rowGroup == "H";
I = data{:, P.cols(data, 'Current')};
Temp = data{:, P.cols(data, 'Temperature')};
X = motion_features(data, P);

% k of the motion template: leave-cycle-out RMSE on healthy rows
meanRMSE_H = zeros(size(P.kGrid));
for i = 1:numel(P.kGrid)
    Yk = knn_target(X, I, data.cycle, isHealthy, P.kGrid(i));
    meanRMSE_H(i) = mean(sqrt(mean((I(isHealthy, :) - Yk(isHealthy, :)).^2)));
end
kTable = table(P.kGrid', meanRMSE_H', 'VariableNames', {'k', 'meanRMSE_H'});
[~, best] = min(meanRMSE_H);
kBest = P.kGrid(best);

Y_knn = knn_target(X, I, data.cycle, isHealthy, kBest);
Y_ols = ols_target(X, I, Temp, data.cycle, isHealthy, 10, 1);
targetMetrics = [evaluate(I, Y_knn, rowGroup, "knn"); evaluate(I, Y_ols, rowGroup, "ols")];
rmseH = groupsummary(targetMetrics(targetMetrics.group == "H", :), 'method', 'mean', 'RMSE');
[~, iBest] = min(rmseH.mean_RMSE);
targetMethod = rmseH.method(iBest);
Y = Y_knn;
if targetMethod == "ols", Y = Y_ols; end

[frictionC, frictionFit] = fit_temperature_term(abs(I - Y), Temp, isHealthy);

fprintf('s2: kNN k = %d | target method = %s | mean RMSE on H: knn %.3f, ols %.3f A\n', ...
    kBest, targetMethod, rmseH.mean_RMSE(rmseH.method == "knn"), rmseH.mean_RMSE(rmseH.method == "ols"));

G = struct('Y', Y, 'Y_knn', Y_knn, 'Y_ols', Y_ols, 'targetMethod', targetMethod, 'kBest', kBest, ...
    'kTable', kTable, 'targetMetrics', targetMetrics, 'frictionC', frictionC, ...
    'frictionFit', frictionFit, 'rowGroup', rowGroup, 'isHealthy', isHealthy);
save(fullfile(P.paths.results, 'target_current.mat'), '-struct', 'G');
writetable(targetMetrics, fullfile(P.paths.results, 'target_metrics.csv'));
plot_target(data, I, G, cs, P);
end

%% ----------------------------------------------------------- features
function X = motion_features(T, P)
% Joint speeds at t-1, t, t+1 (inside the cycle) divided by vMax: n-by-18.
V = T{:, P.cols(T, 'Speed')} ./ P.vMax;
starts = [true; diff(T.cycle) ~= 0];
ends = [starts(2:end); true];
prevIdx = (1:height(T))' - 1; prevIdx(starts) = find(starts);
nextIdx = (1:height(T))' + 1; nextIdx(ends) = find(ends);
X = [V(prevIdx, :), V, V(nextIdx, :)];
end

%% ------------------------------------------------------------ estimators
function Y = knn_target(X, I, cyc, isHealthy, k)
ref = find(isHealthy);
Xr = X(ref, :); Ir = I(ref, :); cycR = cyc(ref);
normR = sum(Xr.^2, 2)';
Y = zeros(size(I));
for s = 1:1000:size(X, 1)
    q = s:min(s + 999, size(X, 1));
    Dq = sum(X(q, :).^2, 2) + normR - 2 * X(q, :) * Xr';   % squared distances
    Dq(cyc(q) == cycR') = Inf;                              % leave own cycle out
    [~, nn] = mink(Dq, k, 2);
    for j = 1:size(I, 2)
        Ij = Ir(:, j);
        Y(q, j) = median(Ij(nn), 2);
    end
end
end

function Y = ols_target(X, I, Temp, cyc, isHealthy, nFolds, seed)
n = size(X, 1);
Y = zeros(size(I));
hc = unique(cyc(isHealthy));
rng(seed);
fold = zeros(size(hc));
fold(randperm(numel(hc))) = mod(0:numel(hc) - 1, nFolds) + 1;
[tf, loc] = ismember(cyc, hc);
foldOfRow = zeros(n, 1);
foldOfRow(tf & isHealthy) = fold(loc(tf & isHealthy));
for j = 1:size(I, 2)
    A = [ones(n, 1), X, sign(X(:, 6 + j)), Temp(:, j)];
    beta = A(isHealthy, :) \ I(isHealthy, j);            % non-H rows: model on all H
    Y(~isHealthy, j) = A(~isHealthy, :) * beta;
    for f = 1:nFolds                                      % H rows: out-of-fold
        test = foldOfRow == f;
        beta = A(isHealthy & ~test, :) \ I(isHealthy & ~test, j);
        Y(test, j) = A(test, :) * beta;
    end
end
end

function M = evaluate(I, Y, group, methodName)
groups = categories(group);
rows = {};
for g = 1:numel(groups)
    idx = group == groups{g};
    for j = 1:size(I, 2)
        e = I(idx, j) - Y(idx, j);
        r2 = 1 - sum(e.^2) / sum((I(idx, j) - mean(I(idx, j))).^2);
        rows(end+1, :) = {string(methodName), string(groups{g}), sprintf("J%d", j-1), ...
            sqrt(mean(e.^2)), r2, mean(abs(e))}; %#ok<AGROW>
    end
end
M = cell2table(rows, 'VariableNames', {'method', 'group', 'joint', 'RMSE', 'R2', 'meanAbsErr'});
end

%% ---------------------------------------------- temperature term (eq.3)
function [C, fitInfo] = fit_temperature_term(epsilon, Temp, isHealthy)
% Paper eq.(3): g(t) = (c1*exp(c0) + c3*exp(c2*t))^2. Bin temperature on H
% rows, take the median epsilon per bin m(t) and fit g(t) ~ median(m)/m(t),
% so that epsilon*g no longer depends on temperature. c0 and c1 only appear
% as the product A = c1*exp(c0), so c0 = 0 and c1 = A. Fitted with a centred
% temperature for stability: c3*exp(c2*t) = B*exp(c2*(t - t0)),
% c3 = B*exp(-c2*t0) (fminsearch, multi-start, log-space least squares).
% Friction changes slowly with temperature, so |c2| <= c2Max per °C
% (c2 = c2Max*tanh(q)); without the bound the fit chases noise between bins.
C = zeros(size(epsilon, 2), 4);
fitInfo = struct('binCenter', {}, 'binMedian', {}, 'target', {}, 'gFit', {});
for j = 1:size(epsilon, 2)
    t = Temp(isHealthy, j);
    e = epsilon(isHealthy, j);
    edges = floor(min(t)):0.5:ceil(max(t));
    [~, ~, bin] = histcounts(t, edges);
    centers = edges(1:end-1) + 0.25;
    m = accumarray(bin(bin > 0), e(bin > 0), [numel(centers), 1], @median, NaN);
    cnt = accumarray(bin(bin > 0), 1, [numel(centers), 1]);
    ok = cnt >= 20 & m > 0;
    tc = centers(ok)';
    target = median(m(ok)) ./ m(ok);
    t0 = mean(tc);
    c2Max = 0.3;
    gc = @(p) max((p(1) + p(2) * exp(c2Max * tanh(p(3)) * (tc - t0))).^2, 1e-12);
    cost = @(p) sum((log(gc(p)) - log(target)).^2);
    bestCost = Inf;
    for c2s = [-0.2 -0.05 0.05 0.2]
        for split = [0.25 0.75]
            [p, fval] = fminsearch(cost, [split, 1 - split, atanh(c2s / c2Max)], ...
                optimset('Display', 'off', 'MaxFunEvals', 6000, 'MaxIter', 6000));
            if fval < bestCost, best = p; bestCost = fval; end
        end
    end
    c2 = c2Max * tanh(best(3));
    C(j, :) = [0, best(1), c2, best(2) * exp(-c2 * t0)];   % [c0 c1 c2 c3]
    fitInfo(j).binCenter = tc;
    fitInfo(j).binMedian = m(ok);
    fitInfo(j).target = target;
    fitInfo(j).gFit = temperature_term(tc, C(j, :));
end
end

function g = temperature_term(t, c)
% Paper eq.(3), right-hand term: (c1*exp(c0) + c3*exp(c2*t))^2
g = (c(2) * exp(c(1)) + c(4) * exp(c(3) .* t)).^2;
end

%% --------------------------------------------------------------- figures
function plot_target(T, I, G, cs, P)
fig = P.paths.figures;
Ys = {G.Y_knn, G.Y_ols};
names = ["knn", "ols"];
grp = G.rowGroup;

% 1. Actual vs estimated target, one H and one PS cycle
cH  = cs.cycle(find(cs.group == "H"  & cs.session == 2, 1));
cPS = cs.cycle(find(cs.group == "PS" & cs.session == 2, 1));
f = figure('Visible', 'off', 'Position', [0 0 1400 800]);
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact');
c = [cH, cPS];
for row = 1:2
    idx = find(T.cycle == c(row));
    for j = [2 3 5]
        ax = nexttile(tl);
        plot(ax, I(idx, j), 'k.-', 'LineWidth', 1.2, 'DisplayName', 'actual x'); hold(ax, 'on');
        for m = 1:2
            plot(ax, Ys{m}(idx, j), '--', 'LineWidth', 1.2, 'DisplayName', "target y (" + names(m) + ")");
        end
        ps = T.Robot_ProtectiveStop(idx);
        if any(ps)
            plot(ax, find(ps), I(idx(ps), j), 'rx', 'MarkerSize', 9, 'LineWidth', 1.5, 'DisplayName', 'ProtectiveStop');
        end
        grid(ax, 'on');
        title(ax, sprintf('cycle %d (%s) — %s', c(row), string(grp(idx(1))), P.jointNames{j}));
        if j == 2, ylabel(ax, 'current [A]'); legend(ax, 'show', 'Location', 'best'); end
        if row == 2, xlabel(ax, 'sample in cycle'); end
    end
end
title(tl, 'Actual current vs estimated target current (healthy cycle on top, protective-stop cycle below)');
save_fig(f, fig, 's2_actual_vs_target.png');

% 2. RMSE per joint, method and group
f = figure('Visible', 'off', 'Position', [0 0 1300 450]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact');
groups = categories(grp);
for m = 1:2
    ax = nexttile(tl);
    R = zeros(6, numel(groups));
    for g = 1:numel(groups)
        idx = grp == groups{g};
        R(:, g) = sqrt(mean((I(idx, :) - Ys{m}(idx, :)).^2))';
    end
    bar(ax, categorical(P.jointNames), R);
    title(ax, "Method: " + names(m)); ylabel(ax, 'RMSE [A]'); grid(ax, 'on');
    legend(ax, groups, 'Location', 'northeast');
end
title(tl, 'Target-current error (H = out-of-cycle prediction)');
save_fig(f, fig, 's2_rmse_by_group.png');

% 3. k selection
f = figure('Visible', 'off', 'Position', [0 0 600 400]);
plot(G.kTable.k, G.kTable.meanRMSE_H, 'o-', 'LineWidth', 1.5); grid on;
xlabel('k (neighbours)'); ylabel('mean RMSE on H, leave-cycle-out [A]');
title('Choice of k for the motion template');
save_fig(f, fig, 's2_knn_k_selection.png');

% 4. Temperature term of omega
f = figure('Visible', 'off', 'Position', [0 0 1400 450]);
tl = tiledlayout(f, 1, 6, 'TileSpacing', 'compact');
for j = 1:6
    ax = nexttile(tl);
    plot(ax, G.frictionFit(j).binCenter, G.frictionFit(j).target, 'ko'); hold(ax, 'on');
    tj = T{:, "Temperature_J" + (j-1)};
    tt = linspace(min(tj), max(tj), 100);
    plot(ax, tt, temperature_term(tt, G.frictionC(j, :)), 'b-', 'LineWidth', 1.5);
    grid(ax, 'on'); title(ax, P.jointNames{j}); xlabel(ax, 'T [°C]');
    if j == 1, ylabel(ax, 'g(t) = (c_1e^{c_0} + c_3e^{c_2t})^2'); end
end
title(tl, 'Fitted temperature term of \omega (dots: median(\epsilon)/\epsilon(t) on healthy rows)');
save_fig(f, fig, 's2_temperature_term_fit.png');
end

function save_fig(f, figDir, name)
exportgraphics(f, fullfile(figDir, name), 'Resolution', 120);
close(f);
end
