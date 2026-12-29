function R = s6_rul(P, D, A)
%S6_RUL Stage 6 — knowledge-based EoL/RUL model of the paper (Sec. V) + L10 baseline.
%   R = s6_rul(P, D, A)   (inputs loaded from results/ when omitted)
%   1. Reference model ref(delta) (eq.6) and its EoL via L10 (eq.7):
%      reproduces alpha_L = 139.02 and EoL = 17.293 million cycles.
%   2. Synthetic training set (Sec. V-D) from the paper's faulty distribution F
%      (lognormal with the published mean/median; time relation uniform).
%   3. Model M (eq.9): per cycle bin the best of 6 approximation functions.
%      Paper criterion = least absolute distance; variant = BIC (penalises
%      complexity). Global AIC/BIC of every function is reported.
%   4. EoL of every UR3 joint (eq.10, binary search, tol 0.001) from its
%      current healthy alpha (session 2), with a bootstrap 95 % CI; the
%      dataset has no cycle count, so delta_now = 0 and RUL = EoL.
%   5. Held-out test on F (eq.11), L10 gearbox baseline, EoL implied by every cycle.
%   Saves results/rul_results.mat/.csv, rul_per_cycle.csv, rul_model_selection.csv, s6_* figures.
%
%   H = s6_rul('helpers') returns the model functions used by the tests.

if nargin >= 1 && (ischar(P) || isstring(P)) && P == "helpers"
    R = struct('reference', @reference_model, 'referenceEol', @reference_eol, ...
        'temporal', @temporal_alpha, 'predict', @predict_rul, 'accuracy', @rul_accuracy, ...
        'forwardBackward', @forward_backward_alpha, 'trainM', @train_model_M, ...
        'synthetic', @make_synthetic, 'l10', @gearbox_l10);
    return
end
if nargin < 1, P = ur3_params(); end
if nargin < 2, D = load(fullfile(P.paths.results, 'ur3_clean.mat')); end
if nargin < 3, A = load(fullfile(P.paths.results, 'alpha_per_cycle.mat')); end
data = D.data;
cs = D.cycleSummary;
alpha = A.alphaCycle;
isH = cs.group == "H";

%% 1. Reference model
Rref = reference_eol(P);

%% 2-3. Synthetic set and model M
aH = alpha(isH, :);
xbar = mean(aH(aH < P.Omega));                    % eq.(5): mean healthy alpha below Omega
rng(P.seed);
F_alpha = exp(P.paperF.mu + P.paperF.sigma * randn(P.paperF.n, 1));
F_u = rand(P.paperF.n, 1);
Syn = make_synthetic(F_u, F_alpha, P);
M = train_model_M(Syn.delta, Syn.alpha, 0.5, "distance");
Mbic = train_model_M(Syn.delta, Syn.alpha, 0.5, "bic");
selection = family_ic(M, Syn);
evalMain = evaluate_rul_model(F_u, F_alpha, xbar, P, 0.7, 1);

%% 4. EoL per joint (current healthy state = H cycles of session 2)
inS2 = isH & cs.session == 2;
alpha0 = median(alpha(inS2, :), 1)';
eolModel = zeros(6, 1); eolBic = zeros(6, 1); ciLo = zeros(6, 1); ciHi = zeros(6, 1);
L10h = zeros(6, 1); eolL10 = zeros(6, 1);
cyclesPerHour = 3600 / median(cs.duration_s(isH));
dataS2 = data(ismember(data.cycle, cs.cycle(inS2)), :);
a2 = alpha(inS2, :);
for j = 1:6
    eolModel(j) = predict_rul(alpha0(j), xbar, P.lambda, M, 0, P);
    eolBic(j) = predict_rul(alpha0(j), xbar, P.lambda, Mbic, 0, P);
    rng(j);
    boot = zeros(P.nBoot, 1);
    for b = 1:P.nBoot
        a0 = median(a2(randi(size(a2, 1), size(a2, 1), 1), j));
        boot(b) = predict_rul(a0, xbar, P.lambda, M, 0, P);
    end
    boot = sort(boot);
    ciLo(j) = boot(round(0.025 * P.nBoot)); ciHi(j) = boot(round(0.975 * P.nBoot));
    tau = dataS2{:, "Current_J" + (j-1)} * P.torqueConst(j) * P.gearRatio(j);
    L10h(j) = gearbox_l10(dataS2{:, "Speed_J" + (j-1)}, tau, P.sampleTime, j, P);
    eolL10(j) = L10h(j) * cyclesPerHour / 1e6;
end
[~, fwdAlpha] = forward_backward_alpha(alpha0(2), 0, 20, P);     % eq.(8) example (J1)
jointRul = table(string(P.jointNames'), alpha0, eolModel, ciLo, ciHi, eolModel, eolBic, L10h, eolL10, ...
    'VariableNames', {'joint', 'alpha0', 'eol_model', 'eol_ci_lo', 'eol_ci_hi', 'rul_model', ...
    'eol_model_bic', 'L10_hours', 'eol_L10'});

%% 5. EoL implied by every cycle (GUI)
eolPerCycle = NaN(height(cs), 6);
for k = 1:height(cs)
    for j = 1:6
        eolPerCycle(k, j) = predict_rul(alpha(k, j), xbar, P.lambda, M, 0, P);
    end
end
rulPerCycle = [cs(:, {'cycle', 'session', 'group'}), ...
    array2table(eolPerCycle, 'VariableNames', strcat("eol_", P.jointNames))];

fprintf('s6: alpha_L = %.2f (paper %.2f), EoL_ref = %.3f (paper %.3f) million cycles\n', ...
    Rref.alphaL, P.alphaL, Rref.eol, P.eolRef);
fprintf('s6: EoL per joint [M cycles] %s | BIC variant %s\n', mat2str(eolModel', 3), mat2str(eolBic', 3));
fprintf('s6: held-out test (eq.11): median %.1f%%, share >= 90%% %.1f%% (n = %d)\n', ...
    100 * evalMain.medianAcc, 100 * evalMain.within10pct, evalMain.nTest);

R = struct('Rref', Rref, 'xbar', xbar, 'Syn', Syn, 'M', M, 'Mbic', Mbic, 'selection', selection, ...
    'evalMain', evalMain, 'jointRul', jointRul, 'rulPerCycle', rulPerCycle, 'fwdAlpha', fwdAlpha, ...
    'cyclesPerHour', cyclesPerHour);
save(fullfile(P.paths.results, 'rul_results.mat'), '-struct', 'R');
writetable(jointRul, fullfile(P.paths.results, 'rul_results.csv'));
writetable(rulPerCycle, fullfile(P.paths.results, 'rul_per_cycle.csv'));
writetable(selection, fullfile(P.paths.results, 'rul_model_selection.csv'));
plot_rul(P, R);
end

%% ===================================================== paper model (V-A..E)
function [a, delta] = reference_model(delta, P, inverse)
% eq.(6): ref(delta) = 3.453 exp(0.2122 delta) + 0.3795; inverse gives delta.
if nargin < 3, inverse = false; end
if ~inverse
    a = P.refA * exp(P.refB * delta) + P.refC;
else
    a = delta;
    delta = log((a - P.refC) / P.refA) / P.refB;
end
end

function R = reference_eol(P)
% Sec. V-B: L = 60 % at 15 M cycles -> alpha_L = ref(15)/0.6 -> EoL = ref^-1(alpha_L).
R.alpha15 = reference_model(15, P);
R.alphaL = R.alpha15 / P.L_at15M;
[~, R.eol] = reference_model(R.alphaL, P, true);
R.relErrAlphaL = (R.alphaL - P.alphaL) / P.alphaL;
R.relErrEol = (R.eol - P.eolRef) / P.eolRef;
end

function out = temporal_alpha(in, alpha0, xbar, lambda, inverse)
% eq.(5): alpha0 exp(delta lambda) + xbar; inverse = eq.(10) (NaN if a <= xbar).
if nargin < 5, inverse = false; end
if ~inverse
    out = alpha0 .* exp(in .* lambda) + xbar;
else
    ratio = (in - xbar) ./ alpha0;
    out = log(ratio) ./ lambda;
    out(ratio <= 0) = NaN;
end
end

function [deltaSteps, alphaSteps] = forward_backward_alpha(alphaN, n, nForward, P)
% eq.(8): alpha one million cycles back/forward = alpha / or * 1.2364.
back = n:-1:1;
fwd = 1:nForward;
deltaSteps = [n - back, n, n + fwd];
alphaSteps = [alphaN ./ P.rocFactor .^ back, alphaN, alphaN .* P.rocFactor .^ fwd];
end

function [eol, rul] = predict_rul(alpha0, xbar, lambda, M, deltaNow, P, deltaMax)
% eq.(10): delta with delta = ln((M(delta) - xbar)/alpha0)/lambda, bisection.
if nargin < 7, deltaMax = 100; end
h = @(d) d - temporal_alpha(M.eval(d), alpha0, xbar, lambda, true);
lo = 0; hi = deltaMax;
hLo = h(lo); hHi = h(hi);
if isnan(hLo) || isnan(hHi) || sign(hLo) == sign(hHi)
    eol = NaN;
    if ~isnan(hLo) && hLo > 0, eol = 0; end           % already beyond M at delta = 0
else
    while (hi - lo) > P.searchTol
        mid = (lo + hi) / 2;
        hMid = h(mid);
        if isnan(hMid) || sign(hMid) == sign(hLo)
            lo = mid; hLo = hMid;
        else
            hi = mid;
        end
    end
    eol = (lo + hi) / 2;
end
rul = eol - deltaNow;
end

function acc = rul_accuracy(deltaTrue, deltaPred)
% eq.(11)
acc = 1 - abs(deltaTrue - deltaPred) ./ deltaTrue;
end

function [L10h, info] = gearbox_l10(speedRad, torqueNm, dt, joint, P)
% eq.(7): L10 = Ln (n_rated/n_avg) (tau_rated/tau_avg)^3 with load-spectrum averages.
nIn = abs(speedRad) * 60 / (2 * pi) * P.gearRatio(joint);
moving = nIn > 0;
t = dt * ones(size(nIn));
nAvg = sum(nIn(moving) .* t(moving)) / sum(t);
tauAvg = (sum(nIn(moving) .* t(moving) .* abs(torqueNm(moving)).^3) / sum(nIn(moving) .* t(moving)))^(1/3);
L10h = P.l10.Ln * (P.l10.nRated / nAvg) * (P.l10.tauRated(joint) / tauAvg)^3;
info = struct('nAvgRpm', nAvg, 'tauAvgNm', tauAvg);
end

%% ============================================ synthetic set and model M
function Syn = make_synthetic(Fu, Falpha, P, seed)
% Sec. V-D: the min/max envelope of F over the normalised axis is the
% occurrence area; 1500 points are drawn uniformly inside it. A moving
% average of F is aligned with ref to map the axis to cycles (our reading:
% s = argmin sum (log MA(u) - log ref((u+s) EoL_ref))^2, delta = (u+s) EoL_ref).
if nargin < 4, seed = 1; end
nBins = 10; window = 15;
Fu = Fu(:); Falpha = Falpha(:);
edges = linspace(0, 1, nBins + 1);
centers = (edges(1:end-1) + edges(2:end)) / 2;
[~, ~, bin] = histcounts(Fu, edges);
lo = accumarray(bin, Falpha, [nBins 1], @min, NaN);
hi = accumarray(bin, Falpha, [nBins 1], @max, NaN);
ok = ~isnan(lo);
lo = max(interp1(centers(ok), lo(ok), centers, 'linear', 'extrap')', min(Falpha));
hi = interp1(centers(ok), hi(ok), centers, 'linear', 'extrap')';
rng(seed);
u = rand(P.nSynthetic, 1);
loU = interp1(centers, lo, u, 'linear', 'extrap');
hiU = interp1(centers, hi, u, 'linear', 'extrap');
a = loU + rand(P.nSynthetic, 1) .* (hiU - loU);
[uS, order] = sort(Fu);
ma = movmean(Falpha(order), window);
eol = reference_eol(P).eol;
s = fminbnd(@(s) sum((log(ma) - log(reference_model(max(uS + s, 0) * eol, P))).^2), -1, 1);
Syn = struct('u', u, 'alpha', a, 'delta', max(u + s, 0) * eol, 'offset', s, 'eolRef', eol, ...
    'envelope', table(centers', lo, hi, 'VariableNames', {'u', 'lo', 'hi'}), ...
    'F', table(Fu, Falpha, max(Fu + s, 0) * eol, 'VariableNames', {'u', 'alpha', 'delta'}), ...
    'maU', uS, 'ma', ma);
end

function M = train_model_M(delta, alpha, binWidth, criterion)
% eq.(9): fit a family of functions to (delta, alpha); in every bin of
% binWidth million cycles pick the best one. criterion "distance" (paper:
% least cumulative absolute distance) or "bic" (n ln(RSS/n) + k ln n).
if nargin < 3, binWidth = 0.5; end
if nargin < 4, criterion = "distance"; end
delta = delta(:); alpha = alpha(:);
fam = struct('name', {}, 'f', {}, 'k', {});
fam(end+1) = struct('name', "constant", 'f', poly_f(polyfit(delta, alpha, 0)), 'k', 1);
fam(end+1) = struct('name', "linear", 'f', poly_f(polyfit(delta, alpha, 1)), 'k', 2);
fam(end+1) = struct('name', "quadratic", 'f', poly_f(polyfit(delta, alpha, 2)), 'k', 3);
fam(end+1) = struct('name', "cubic", 'f', poly_f(polyfit(delta, alpha, 3)), 'k', 4);
B = [ones(size(delta)), log1p(delta)] \ alpha;
fam(end+1) = struct('name', "log", 'f', @(d) B(1) + B(2) * log1p(d), 'k', 2);
cost = @(p) sum((p(1) * exp(p(2) * delta) + p(3) - alpha).^2);
pe = fminsearch(cost, [median(alpha), 0.01, 0], optimset('Display', 'off', 'MaxFunEvals', 1e4, 'MaxIter', 1e4));
fam(end+1) = struct('name', "exponential", 'f', @(d) pe(1) * exp(pe(2) * d) + pe(3), 'k', 3);

edges = (floor(min(delta) / binWidth):ceil(max(delta) / binWidth)) * binWidth;
nBins = numel(edges) - 1;
[~, ~, bin] = histcounts(delta, edges);
choice = zeros(nBins, 1);
score = NaN(nBins, numel(fam));
for b = 1:nBins
    idx = bin == b;
    n = nnz(idx);
    if n == 0, continue; end
    for k = 1:numel(fam)
        r = alpha(idx) - fam(k).f(delta(idx));
        if criterion == "bic"
            score(b, k) = n * log(sum(r.^2) / n) + fam(k).k * log(n);
        else
            score(b, k) = sum(abs(r));
        end
    end
    [~, choice(b)] = min(score(b, :));
end
filled = find(choice > 0);
for b = find(choice == 0)'
    [~, i] = min(abs(filled - b));
    choice(b) = choice(filled(i));
end
M = struct('family', fam, 'edges', edges, 'choice', choice, 'score', score, 'criterion', criterion);
M.eval = @(d) eval_M(d, fam, edges, choice);
end

function f = poly_f(p)
f = @(d) polyval(p, d);
end

function y = eval_M(d, fam, edges, choice)
% Outside the trained range M is held at its boundary value.
y = zeros(size(d));
dc = min(max(d, edges(1)), edges(end));
b = discretize(dc, edges);
b(isnan(b)) = numel(choice);
for k = 1:numel(d)
    y(k) = fam(choice(b(k))).f(dc(k));
end
end

function T = family_ic(M, Syn)
% Global AIC/BIC of every function on the whole synthetic set + how often
% each is chosen by the paper criterion and by BIC per bin.
n = numel(Syn.delta);
rows = {};
Mb = train_model_M(Syn.delta, Syn.alpha, 0.5, "bic");
for k = 1:numel(M.family)
    r = Syn.alpha - M.family(k).f(Syn.delta);
    rss = sum(r.^2);
    kk = M.family(k).k + 1;                               % + noise variance
    rows(end+1, :) = {M.family(k).name, M.family(k).k, rss, n * log(rss / n) + 2 * kk, ...
        n * log(rss / n) + kk * log(n), nnz(M.choice == k), nnz(Mb.choice == k)}; %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'function', 'nParams', 'RSS', 'AIC', 'BIC', ...
    'binsChosen_paper', 'binsChosen_BIC'});
end

function E = evaluate_rul_model(Fu, Falpha, xbar, P, trainFrac, seed)
% Sec. V-F: train M on synthetic data from part of F, predict the EoL of the
% held-out observations: alpha0 = (alpha_fail - xbar)/exp(lambda delta_gt).
rng(seed);
n = numel(Fu);
perm = randperm(n);
nTrain = round(trainFrac * n);
tr = perm(1:nTrain); te = perm(nTrain+1:end);
Syn = make_synthetic(Fu(tr), Falpha(tr), P, seed);
M = train_model_M(Syn.delta, Syn.alpha);
deltaGt = max(Fu(te) + Syn.offset, 0) * Syn.eolRef;
aFail = Falpha(te);
keep = aFail > xbar & deltaGt > 0;
deltaGt = deltaGt(keep); aFail = aFail(keep);
pred = NaN(size(deltaGt));
for k = 1:numel(deltaGt)
    pred(k) = predict_rul((aFail(k) - xbar) / exp(P.lambda * deltaGt(k)), xbar, P.lambda, M, 0, P);
end
acc = rul_accuracy(deltaGt, pred);
E = struct('deltaGt', deltaGt, 'deltaPred', pred, 'accuracy', acc, 'meanAcc', mean(acc, 'omitnan'), ...
    'medianAcc', median(acc, 'omitnan'), 'worstAcc', min(acc), 'nTest', numel(acc), ...
    'within10pct', mean(acc >= 0.9));
end

%% --------------------------------------------------------------- figures
function plot_rul(P, R)
fig = P.paths.figures;
d = linspace(0, 25, 400);
J = R.jointRul;

% Reference model and EoL (paper Fig. 9a)
f = figure('Visible', 'off', 'Position', [0 0 800 500]);
ax = axes(f); hold(ax, 'on');
plot(ax, d, reference_model(d, P), 'b-', 'LineWidth', 1.5, 'DisplayName', 'ref = 3.453e^{0.2122\delta}+0.3795');
plot(ax, 15, R.Rref.alpha15, 'ko', 'MarkerFaceColor', 'k', 'DisplayName', sprintf('\\delta = 15 (L = 60%%): %.1f', R.Rref.alpha15));
yline(ax, R.Rref.alphaL, 'r--', sprintf('\\alpha_L = %.2f (paper %.2f)', R.Rref.alphaL, P.alphaL), 'HandleVisibility', 'off');
xline(ax, R.Rref.eol, 'r-', sprintf('EoL = %.3f (paper %.3f)', R.Rref.eol, P.eolRef), 'HandleVisibility', 'off');
grid(ax, 'on'); xlabel(ax, '\delta [million cycles]'); ylabel(ax, '\alpha'); legend(ax, 'Location', 'northwest');
title(ax, 'Reproduction of the reference model and its EoL (paper Fig. 9a, eq. 6-7)');
save_fig(f, fig, 's6_reference_eol.png');

% Synthetic set and model M (paper Fig. 10-11)
f = figure('Visible', 'off', 'Position', [0 0 1000 550]);
ax = axes(f); hold(ax, 'on');
scatter(ax, R.Syn.delta, R.Syn.alpha, 6, [0.6 0.6 0.6], 'filled', 'DisplayName', 'synthetic (1500)');
scatter(ax, R.Syn.F.delta, R.Syn.F.alpha, 14, 'r', 'filled', 'DisplayName', 'F (faulty)');
dd = linspace(min(R.Syn.delta), max(R.Syn.delta), 300);
for k = 1:numel(R.M.family)
    plot(ax, dd, R.M.family(k).f(dd), '-', 'LineWidth', 0.8, 'DisplayName', R.M.family(k).name);
end
plot(ax, dd, R.M.eval(dd), 'k-', 'LineWidth', 2.5, 'DisplayName', 'model M (paper criterion)');
plot(ax, dd, R.Mbic.eval(dd), 'k--', 'LineWidth', 1.8, 'DisplayName', 'model M (BIC criterion)');
set(ax, 'YScale', 'log'); grid(ax, 'on'); xlabel(ax, '\delta [million cycles]'); ylabel(ax, '\alpha (log)');
legend(ax, 'Location', 'eastoutside');
title(ax, 'Synthetic training set and model M (paper Fig. 10-11)');
save_fig(f, fig, 's6_synthetic_model_M.png');

% Joint EoL (paper Fig. 13) with bootstrap CI
f = figure('Visible', 'off', 'Position', [0 0 1000 550]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact');
ax = nexttile(tl); hold(ax, 'on');
dd = linspace(0, 40, 400);
plot(ax, dd, R.M.eval(dd), 'k-', 'LineWidth', 2.5, 'DisplayName', 'M_{EoL}(\delta)');
colors = lines(6);
for j = 1:6
    plot(ax, dd, temporal_alpha(dd, J.alpha0(j), R.xbar, P.lambda), '-', 'Color', colors(j, :), ...
        'LineWidth', 1.3, 'DisplayName', J.joint(j));
    if ~isnan(J.eol_model(j))
        plot(ax, J.eol_model(j), R.M.eval(J.eol_model(j)), 'o', 'Color', colors(j, :), ...
            'MarkerFaceColor', colors(j, :), 'HandleVisibility', 'off');
    end
end
set(ax, 'YScale', 'log'); grid(ax, 'on'); ylim(ax, [0.1 500]);
xlabel(ax, '\delta [million cycles]'); ylabel(ax, '\alpha (log)'); legend(ax, 'Location', 'southeast');
title(ax, 'Temporal \alpha (eq. 5) meets M (eq. 10)');
ax = nexttile(tl); hold(ax, 'on');
errorbar(ax, 1:6, J.eol_model, J.eol_model - J.eol_ci_lo, J.eol_ci_hi - J.eol_model, 'o', ...
    'LineWidth', 1.5, 'MarkerFaceColor', 'auto', 'DisplayName', 'paper criterion (95% bootstrap CI)');
plot(ax, 1:6, J.eol_model_bic, 'kx', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'BIC criterion');
set(ax, 'XTick', 1:6, 'XTickLabel', J.joint); grid(ax, 'on'); xlim(ax, [0.5 6.5]);
ylabel(ax, 'EoL [million cycles]'); legend(ax, 'Location', 'southoutside');
title(ax, 'EoL per joint');
save_fig(f, fig, 's6_joint_eol.png');

% Model vs L10
f = figure('Visible', 'off', 'Position', [0 0 800 450]);
ax = axes(f);
bar(ax, categorical(J.joint), [J.eol_model, J.eol_L10]);
set(ax, 'YScale', 'log'); grid(ax, 'on'); ylabel(ax, 'EoL [million cycles] (log)');
legend(ax, {'knowledge-based model (paper)', 'L10 gearbox baseline'}, 'Location', 'northwest');
title(ax, 'Predicted EoL per joint: paper model vs L10 baseline');
save_fig(f, fig, 's6_eol_vs_L10.png');

% Held-out accuracy (eq. 11)
E = R.evalMain;
f = figure('Visible', 'off', 'Position', [0 0 800 450]);
ax = axes(f);
scatter(ax, E.deltaGt, E.accuracy, 20, 'filled'); grid(ax, 'on');
yline(ax, 0.903, 'r--', 'paper worst case 90.3%');
xlabel(ax, '\delta ground truth [million cycles]'); ylabel(ax, 'accuracy (eq. 11)'); ylim(ax, [-1 1.05]);
title(ax, sprintf('Held-out test: median %.1f%%, %.1f%% of joints >= 90%% (n = %d; axis clipped at -100%%)', ...
    100 * E.medianAcc, 100 * E.within10pct, E.nTest));
save_fig(f, fig, 's6_test_accuracy.png');
end

function save_fig(f, figDir, name)
exportgraphics(f, fullfile(figDir, name), 'Resolution', 120);
close(f);
end
