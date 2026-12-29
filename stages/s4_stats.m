function S = s4_stats(P, D, A)
%S4_STATS Stage 4 — does alpha reflect the joint condition? (paper Sec. IV)
%   S = s4_stats(P, D, A)   (inputs loaded from results/ when omitted)
%   1. Group tests H vs PS and H vs GL, all cycles and session 2 only:
%      Mann-Whitney U (tie corrected), permutation test on the median
%      difference, Bonferroni over 6 joints, AUC = P(alpha_other > alpha_H).
%   2. Bootstrap 95 % CIs of the medians, of their difference and of the AUC.
%   3. Validity: is a high PS alpha only the transient of the stop itself?
%      PS alpha is recomputed without +-P.psWindow samples around every
%      ProtectiveStop row, and from the samples before the first stop only.
%   4. Sensitivity of the AUC to the adaptations (target knn/ols,
%      temperature term fitted/neutral, topK 1/3) — Simulink runs from s3.
%   Saves results/alpha_validation.mat and alpha_*.csv, s4_* figures.
%
%   H = s4_stats('helpers') returns the statistics functions for the tests:
%   H.mannWhitney(a, b), H.rankTies(x), H.permutation(a, b, nPerm, seed),
%   H.bootCI(fun, a, b, nBoot, seed).

if nargin >= 1 && (ischar(P) || isstring(P)) && P == "helpers"
    S = struct('mannWhitney', @mann_whitney_u, 'rankTies', @rank_with_ties, ...
        'permutation', @permutation_test, 'bootCI', @boot_ci);
    return
end
if nargin < 1, P = ur3_params(); end
if nargin < 2, D = load(fullfile(P.paths.results, 'ur3_clean.mat')); end
if nargin < 3, A = load(fullfile(P.paths.results, 'alpha_per_cycle.mat')); end
cs = D.cycleSummary;
alpha = A.alphaCycle;

groupStats = group_tests(alpha, cs, P);
bootstrapCI = bootstrap_table(alpha, cs, P);
validity = ps_validity(D.data, A.alphaSeries, alpha, cs, P);
sensitivity = sensitivity_table(A.variants, cs, P);

g = groupStats(groupStats.comparison == "H vs PS" & groupStats.scope == "all", :);
fprintf('s4: H vs PS AUC per joint %s | Bonferroni p max %.2g\n', mat2str(g.AUC', 2), max(g.pBonferroni));
fprintf('s4: PS without +-%d samples around the stop: AUC %s\n', P.psWindow, ...
    mat2str(validity.AUC_withoutStopWindow', 2));
fprintf('s4: sensitivity mean AUC %s\n', mat2str(sensitivity.meanAUC', 2));

S = struct('groupStats', groupStats, 'bootstrapCI', bootstrapCI, 'validity', validity, ...
    'sensitivity', sensitivity);
save(fullfile(P.paths.results, 'alpha_validation.mat'), '-struct', 'S');
writetable(groupStats, fullfile(P.paths.results, 'alpha_group_tests.csv'));
writetable(bootstrapCI, fullfile(P.paths.results, 'alpha_bootstrap_ci.csv'));
writetable(validity, fullfile(P.paths.results, 'alpha_validity_ps.csv'));
writetable(sensitivity, fullfile(P.paths.results, 'alpha_sensitivity.csv'));
plot_stats(alpha, cs, S, P);
end

%% ----------------------------------------------------------- group tests
function T = group_tests(alpha, cs, P)
rows = {};
for cmp = ["PS", "GL"]
    for sc = ["all", "session 2"]
        inScope = true(height(cs), 1);
        if sc == "session 2", inScope = cs.session == 2; end
        for j = 1:6
            a = alpha(cs.group == "H" & inScope, j);
            b = alpha(cs.group == cmp & inScope, j);
            if numel(b) < 5, continue; end
            mw = mann_whitney_u(a, b);
            rows(end+1, :) = {"H vs " + cmp, sc, string(P.jointNames{j}), numel(a), numel(b), ...
                median(a), median(b), mean(a > P.Omega), mean(b > P.Omega), mean(a > P.O), mean(b > P.O), ...
                mw.p, min(1, 6 * mw.p), permutation_test(a, b, P.nPerm, j), mw.auc, mw.r}; %#ok<AGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'comparison', 'scope', 'joint', 'nH', 'nOther', ...
    'medianH', 'medianOther', 'fracH_aboveOmega', 'fracOther_aboveOmega', 'fracH_aboveO', ...
    'fracOther_aboveO', 'pMannWhitney', 'pBonferroni', 'pPermutation', 'AUC', 'effectR'});
end

%% ------------------------------------------------------------- bootstrap
function T = bootstrap_table(alpha, cs, P)
rows = {};
isH = cs.group == "H"; isPS = cs.group == "PS";
for j = 1:6
    a = alpha(isH, j); b = alpha(isPS, j);
    [mH, ciH] = boot_ci(@(x, ~) median(x), a, b, P.nBoot, j);
    [mP, ciP] = boot_ci(@(~, y) median(y), a, b, P.nBoot, j);
    [dM, ciD] = boot_ci(@(x, y) median(y) - median(x), a, b, P.nBoot, j);
    [auc, ciA] = boot_ci(@(x, y) auc_of(x, y), a, b, P.nBoot, j);
    rows(end+1, :) = {string(P.jointNames{j}), mH, ciH(1), ciH(2), mP, ciP(1), ciP(2), ...
        dM, ciD(1), ciD(2), auc, ciA(1), ciA(2)}; %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'joint', 'medianH', 'medianH_lo', 'medianH_hi', ...
    'medianPS', 'medianPS_lo', 'medianPS_hi', 'diffMedian', 'diffMedian_lo', 'diffMedian_hi', ...
    'AUC', 'AUC_lo', 'AUC_hi'});
end

function [est, ci] = boot_ci(fun, a, b, nBoot, seed)
% Percentile bootstrap: both groups resampled with replacement, separately.
a = a(~isnan(a)); b = b(~isnan(b));
est = fun(a, b);
rng(seed);
v = zeros(nBoot, 1);
for k = 1:nBoot
    v(k) = fun(a(randi(numel(a), numel(a), 1)), b(randi(numel(b), numel(b), 1)));
end
v = sort(v);
ci = [v(max(1, round(0.025 * nBoot))), v(round(0.975 * nBoot))];
end

%% -------------------------------------------------------------- validity
function T = ps_validity(data, alphaSeries, alpha, cs, P)
% Is a high PS alpha only the transient of the stop itself? For every PS
% cycle, alpha is taken (a) without +-psWindow samples around every stop,
% (b) from the samples before the first stop only. Taking the max over fewer
% samples lowers it by itself, so each H cycle is masked at the SAME sample
% positions (position-matched AUC): AUC = mean over PS cycles of
% P(alpha_H,masked < alpha_PS,masked) + 0.5 P(=). 95 % CI: bootstrap over PS cycles.
isH = cs.group == "H";
psIds = cs.cycle(cs.group == "PS");
hIds = cs.cycle(isH);
w = P.psWindow;
seriesOf = @(id) alphaSeries(data.cycle == id, :);
Hs = arrayfun(seriesOf, hIds, 'UniformOutput', false);
scoreWin = NaN(numel(psIds), 6);
scoreBefore = NaN(numel(psIds), 6);
for k = 1:numel(psIds)
    a = seriesOf(psIds(k));
    n = size(a, 1);
    stopRows = find(data.Robot_ProtectiveStop(data.cycle == psIds(k)));
    keepWin = true(n, 1);
    for r = stopRows'
        keepWin(max(1, r - w):min(n, r + w)) = false;
    end
    keepBefore = false(n, 1);
    keepBefore(1:max(0, stopRows(1) - w - 1)) = true;
    scoreWin(k, :) = matched_score(a, keepWin, Hs, true);
    scoreBefore(k, :) = matched_score(a, keepBefore, Hs, false);
end
rows = {};
for j = 1:6
    m0 = mann_whitney_u(alpha(isH, j), alpha(cs.group == "PS", j));
    [aW, ciW] = boot_mean(scoreWin(:, j), P.nBoot, j);
    [aB, ciB] = boot_mean(scoreBefore(:, j), P.nBoot, j);
    rows(end+1, :) = {string(P.jointNames{j}), m0.auc, aW, ciW(1), ciW(2), nnz(~isnan(scoreWin(:, j))), ...
        aB, ciB(1), ciB(2), nnz(~isnan(scoreBefore(:, j)))}; %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'joint', 'AUC_allSamples', ...
    'AUC_withoutStopWindow', 'AUC_withoutStopWindow_lo', 'AUC_withoutStopWindow_hi', 'n_withoutStopWindow', ...
    'AUC_beforeFirstStop', 'AUC_beforeFirstStop_lo', 'AUC_beforeFirstStop_hi', 'n_beforeFirstStop'});
end

function score = matched_score(a, keep, Hs, keepTail)
% Share of H cycles whose max over the same sample positions is below the PS max.
score = NaN(1, 6);
mPS = max_rows(a(keep, :));
if all(isnan(mPS)), return; end
n = numel(keep);
mH = NaN(numel(Hs), 6);
for h = 1:numel(Hs)
    nh = size(Hs{h}, 1);
    kh = repmat(keepTail, nh, 1);
    m = min(n, nh);
    kh(1:m) = keep(1:m);
    mH(h, :) = max_rows(Hs{h}(kh, :));
end
score = mean((mH < mPS) + 0.5 * (mH == mPS), 1, 'omitnan');
end

function [m, ci] = boot_mean(x, nBoot, seed)
x = x(~isnan(x));
m = mean(x);
rng(seed);
v = sort(arrayfun(@(~) mean(x(randi(numel(x), numel(x), 1))), 1:nBoot));
ci = [v(max(1, round(0.025 * nBoot))), v(round(0.975 * nBoot))];
end

function m = max_rows(a)
a = a(~any(isnan(a), 2), :);
if isempty(a), m = NaN(1, size(a, 2)); else, m = max(a, [], 1); end
end

%% ----------------------------------------------------------- sensitivity
function T = sensitivity_table(variants, cs, P)
isH = cs.group == "H"; isPS = cs.group == "PS";
rows = {};
for v = variants
    for k = P.topK
        val = v.value.("top" + k);
        auc = zeros(1, 6);
        for j = 1:6
            auc(j) = auc_of(val(isH, j), val(isPS, j));
        end
        rows(end+1, :) = {v.target, v.temperatureTerm, k, ...
            P.paperH.median / median(val(isH, :), 'all'), auc, mean(auc)}; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'target', 'temperatureTerm', 'topK', 'scaleToPaper', 'AUC', 'meanAUC'});
T = splitvars(T, 'AUC', 'NewVariableNames', strcat("AUC_", P.jointNames));
end

%% ------------------------------------------------------------ statistics
function R = mann_whitney_u(a, b)
% Two-sided Mann-Whitney U, normal approximation with tie and continuity
% correction. auc = P(b > a) + 0.5 P(b = a); r = z / sqrt(N).
a = a(:); b = b(:);
a = a(~isnan(a)); b = b(~isnan(b));
n1 = numel(a); n2 = numel(b); N = n1 + n2;
[r, tieSum] = rank_with_ties([a; b]);
U = sum(r(n1+1:end)) - n2 * (n2 + 1) / 2;
mu = n1 * n2 / 2;
sigma = sqrt(n1 * n2 / 12 * ((N + 1) - tieSum / (N * (N - 1))));
z = (U - mu - 0.5 * sign(U - mu)) / sigma;
R = struct('n1', n1, 'n2', n2, 'U', U, 'z', z, 'p', erfc(abs(z) / sqrt(2)), ...
    'auc', U / (n1 * n2), 'r', z / sqrt(N));
end

function a = auc_of(x, y)
R = mann_whitney_u(x, y);
a = R.auc;
end

function [r, tieCorrection] = rank_with_ties(x)
% Average ranks for ties and sum(t^3 - t) over tie groups.
x = x(:);
n = numel(x);
[xs, order] = sort(x);
r = zeros(n, 1);
tieCorrection = 0;
i = 1;
while i <= n
    j = i;
    while j < n && xs(j + 1) == xs(i), j = j + 1; end
    r(order(i:j)) = (i + j) / 2;
    t = j - i + 1;
    tieCorrection = tieCorrection + (t^3 - t);
    i = j + 1;
end
end

function [p, observed] = permutation_test(a, b, nPerm, seed)
% Two-sided permutation test on median(b) - median(a); p = (count+1)/(nPerm+1).
a = a(:); b = b(:);
a = a(~isnan(a)); b = b(~isnan(b));
observed = median(b) - median(a);
pooled = [a; b];
n1 = numel(a);
rng(seed);
count = 0;
for k = 1:nPerm
    idx = randperm(numel(pooled));
    d = median(pooled(idx(n1+1:end))) - median(pooled(idx(1:n1)));
    count = count + (abs(d) >= abs(observed));
end
p = (count + 1) / (nPerm + 1);
end

%% --------------------------------------------------------------- figures
function plot_stats(alpha, cs, S, P)
fig = P.paths.figures;
grp = cs.group;

% 1. alpha per joint and group
f = figure('Visible', 'off', 'Position', [0 0 1500 550]);
tl = tiledlayout(f, 1, 6, 'TileSpacing', 'compact');
for j = 1:6
    ax = nexttile(tl); hold(ax, 'on');
    boxchart(ax, grp, alpha(:, j), 'MarkerStyle', 'none');
    swarmchart(ax, grp, alpha(:, j), 8, 'filled', 'MarkerFaceAlpha', 0.4);
    yline(ax, P.Omega, 'Color', [0.9 0.6 0], 'LineWidth', 1.2);
    yline(ax, P.O, 'r', 'LineWidth', 1.2);
    set(ax, 'YScale', 'log'); grid(ax, 'on'); title(ax, P.jointNames{j});
    if j == 1, ylabel(ax, '\alpha per cycle (scaled, log)'); end
end
title(tl, 'Joint stress \alpha by cycle group (orange: \Omega = 1.03, red: O = 8.87)');
save_fig(f, fig, 's4_alpha_by_group.png');

% 2. pooled vs paper
f = figure('Visible', 'off', 'Position', [0 0 800 550]);
ax = axes(f); hold(ax, 'on');
boxchart(ax, repmat(grp, 6, 1), alpha(:), 'MarkerStyle', '.');
plot(ax, categorical("H"), P.paperH.median, 'kp', 'MarkerSize', 14, 'MarkerFaceColor', 'g');
plot(ax, categorical("PS"), P.paperF.median, 'kp', 'MarkerSize', 14, 'MarkerFaceColor', 'r');
yline(ax, P.Omega, 'Color', [0.9 0.6 0], 'LineWidth', 1.2, 'Label', '\Omega');
yline(ax, P.O, 'r', 'LineWidth', 1.2, 'Label', 'O');
set(ax, 'YScale', 'log'); grid(ax, 'on'); ylabel(ax, '\alpha (scaled, log)');
title(ax, {'All joints pooled', 'stars: paper medians (H = 0.53, F = 11.61)'});
save_fig(f, fig, 's4_alpha_pooled_vs_paper.png');

% 3. confound check: temperature and time of day
f = figure('Visible', 'off', 'Position', [0 0 1300 450]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact');
pooled = mean(alpha, 2);
temp = mean(cs.meanTemp, 2);
ax = nexttile(tl); hold(ax, 'on');
for g = ["H", "PS", "GL"]
    scatter(ax, temp(grp == g), pooled(grp == g), 15, 'filled', 'DisplayName', g);
end
set(ax, 'YScale', 'log'); grid(ax, 'on'); xlabel(ax, 'mean joint temperature of cycle [°C]');
ylabel(ax, 'mean \alpha over joints'); legend(ax); title(ax, '\alpha vs temperature');
ax = nexttile(tl); hold(ax, 'on');
for g = ["H", "PS", "GL"]
    scatter(ax, cs.startTime(grp == g), pooled(grp == g), 15, 'filled', 'DisplayName', g);
end
set(ax, 'YScale', 'log'); grid(ax, 'on'); ylabel(ax, 'mean \alpha over joints'); legend(ax);
title(ax, '\alpha over the day (2 sessions)');
save_fig(f, fig, 's4_alpha_confound_check.png');

% 4. AUC with bootstrap CI + validity variants
f = figure('Visible', 'off', 'Position', [0 0 1000 480]);
ax = axes(f); hold(ax, 'on');
B = S.bootstrapCI; V = S.validity;
x = 1:6;
errorbar(ax, x - 0.15, B.AUC, B.AUC - B.AUC_lo, B.AUC_hi - B.AUC, 'o', 'LineWidth', 1.5, ...
    'MarkerFaceColor', 'auto', 'DisplayName', 'all PS samples (95% bootstrap CI)');
errorbar(ax, x, V.AUC_withoutStopWindow, V.AUC_withoutStopWindow - V.AUC_withoutStopWindow_lo, ...
    V.AUC_withoutStopWindow_hi - V.AUC_withoutStopWindow, 's', 'MarkerSize', 8, 'LineWidth', 1.5, ...
    'DisplayName', sprintf('without \\pm%d samples around the stop (position-matched)', P.psWindow));
errorbar(ax, x + 0.15, V.AUC_beforeFirstStop, V.AUC_beforeFirstStop - V.AUC_beforeFirstStop_lo, ...
    V.AUC_beforeFirstStop_hi - V.AUC_beforeFirstStop, '^', 'MarkerSize', 8, 'LineWidth', 1.5, ...
    'DisplayName', 'before the first stop only (position-matched)');
yline(ax, 0.5, 'k--', 'no separation', 'HandleVisibility', 'off');
set(ax, 'XTick', x, 'XTickLabel', P.jointNames); ylim(ax, [0 1]); grid(ax, 'on');
ylabel(ax, 'AUC = P(\alpha_{PS} > \alpha_H)'); legend(ax, 'Location', 'southoutside', 'Orientation', 'horizontal');
title(ax, 'H vs PS separation: uncertainty and the stop-transient check');
save_fig(f, fig, 's4_auc_ci_validity.png');
end

function save_fig(f, figDir, name)
exportgraphics(f, fullfile(figDir, name), 'Resolution', 120);
close(f);
end
