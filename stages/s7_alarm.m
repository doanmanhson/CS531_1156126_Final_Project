function W = s7_alarm(P, D, A)
%S7_ALARM Stage 7 — from detection to a maintenance decision: alarm policies on alpha.
%   W = s7_alarm(P, D, A)   (inputs loaded from results/ when omitted)
%   The paper raises an early-degradation alarm when alpha >= Omega, one
%   threshold for every joint. This stage keeps the interpretable rule
%   "alarm when some joint j has alpha_j >= theta_j" and learns the thresholds:
%     paper_Omega  theta_j = Omega for all joints (paper, fixed)
%     global_fa    one theta for all joints, healthy false-alarm rate = faTarget
%     global_cost  one theta for all joints, minimum expected cost
%     joint_fa     theta_j = Q_j(q): the same quantile level q of each joint's
%                  healthy alpha; q set so that the healthy false-alarm rate = faTarget
%     joint_cost   theta_j = Q_j(q), q chosen for minimum expected cost (proposed)
%     logit_cost   logistic regression on log alpha (s5), probability cut-off
%                  chosen for minimum cost on inner out-of-fold predictions (benchmark)
%   Expected cost per cycle, in units of one false alarm (inspection):
%     cost = pi * r * (1 - sensitivity) + (1 - pi) * (1 - specificity)
%   r = C_miss / C_falseAlarm (P.costRatio, swept over P.costRatios), pi = PS share
%   of the data (0.39). Only r * pi / (1 - pi) matters, so a small r at this pi
%   also stands for a larger r at a lower, more realistic stop rate.
%   Thresholds are fitted on training cycles only: same 20 x 5-fold CV and
%   session-1 -> session-2 hold-out as s5. A paired bootstrap on the hold-out
%   tests the effects: per-joint vs one threshold (same false-alarm budget,
%   and at minimum cost), proposal vs paper, supervised benchmark vs proposal.
%   For every alarm the joint with the largest alpha_j / theta_j is reported:
%   which joint to inspect first.
%   Saves results/alarm_policy.mat, alarm_*.csv and s7_* figures.
%
%   Run after s3 (needs alpha_per_cycle.mat); uses the s5 helpers.

if nargin < 1, P = ur3_params(); end
if nargin < 2, D = load(fullfile(P.paths.results, 'ur3_clean.mat')); end
if nargin < 3, A = load(fullfile(P.paths.results, 'alpha_per_cycle.mat')); end
H5 = s5_classify('helpers');
cs = D.cycleSummary;
use = cs.group ~= "GL";
y = double(cs.group(use) == "PS");
a = A.alphaCycle(use, :);
ses = cs.session(use);
prior = mean(y);
rs = P.costRatios;
iRef = find(rs == P.costRatio);
policies = ["paper_Omega", "global_fa", "global_cost", "joint_fa", "joint_cost", "logit_cost"];
nP = numel(policies); nR = numel(rs);
ctx = struct('P', P, 'H5', H5, 'prior', prior, 'rs', rs, 'qGrid', 0:0.0025:1);

%% Repeated stratified K-fold CV (same folds as s5)
cvVals = NaN(P.cvRepeats, nP, nR, 4);                 % sens, spec, balAcc, cost
for rep = 1:P.cvRepeats
    fold = H5.folds(y, P.cvFolds, P.seed + rep);
    alarm = false(numel(y), nP, nR);
    for f = 1:P.cvFolds
        te = fold == f; tr = ~te;
        for p = 1:nP
            pol = fit_policy(policies(p), a(tr, :), y(tr), ctx);
            for k = 1:nR
                alarm(te, p, k) = apply_policy(pol(k), a(te, :));
            end
        end
    end
    for p = 1:nP
        for k = 1:nR
            cvVals(rep, p, k, :) = evaluate(y, alarm(:, p, k), rs(k), prior);
        end
    end
end

%% Temporal hold-out: thresholds from session 1, applied to session 2
tr = ses == 1; te = ses == 2;
hoVals = NaN(nP, nR, 4);
hoAlarm = false(nnz(te), nP, nR);
hoTop = zeros(nnz(te), nP);
for p = 1:nP
    pol = fit_policy(policies(p), a(tr, :), y(tr), ctx);
    for k = 1:nR
        [hoAlarm(:, p, k), top] = apply_policy(pol(k), a(te, :));
        hoVals(p, k, :) = evaluate(y(te), hoAlarm(:, p, k), rs(k), prior);
        if k == iRef, hoTop(:, p) = top; end
    end
end
% Effects tested (A - B): per-joint vs one threshold at the same false-alarm
% budget and at minimum cost, the proposal vs the paper, supervised vs proposal.
pairs = ["joint_fa", "global_fa"; "joint_cost", "global_cost"; "joint_cost", "paper_Omega"; ...
         "logit_cost", "joint_cost"];
pairTests = bootstrap_pairs(pairs, policies, y(te), squeeze(hoAlarm(:, :, iRef)), ...
    P.costRatio, prior, P.nBoot, P.seed);

%% Tables
names = ["sensitivity", "specificity", "balancedAcc", "cost"];
summary = table();
for p = 1:nP
    for k = 1:nR
        cvm = squeeze(mean(cvVals(:, p, k, :), 1))';
        cvs = squeeze(std(cvVals(:, p, k, :), 0, 1))';
        row = table(policies(p), rs(k), 'VariableNames', {'policy', 'costRatio'});
        for j = 1:4
            row.(names(j) + "_cv") = cvm(j);
        end
        row.cost_cv_sd = cvs(4);
        for j = 1:4
            row.(names(j) + "_ho") = hoVals(p, k, j);
        end
        summary = [summary; row]; %#ok<AGROW>
    end
end
trivial = table(rs', prior * rs', (1 - prior) * ones(nR, 1), ...
    'VariableNames', {'costRatio', 'cost_neverAlarm', 'cost_alwaysAlarm'});
main = summary(summary.costRatio == P.costRatio, :);

%% Thresholds and joint ranking on all cycles (r = P.costRatio)
jp = fit_policy("joint_cost", a, y, ctx); jp = jp(iRef);
jf = fit_policy("joint_fa", a, y, ctx); jf = jf(1);
hMed = median(a(y == 0, :), 1);
thresholds = table(P.jointNames(:), hMed', jf.theta', jp.theta', repmat(P.Omega, 6, 1), ...
    'VariableNames', {'joint', 'healthyMedian', 'theta_joint_fa', 'theta_joint_cost', 'Omega_paper'});
[alarmAll, topAll] = apply_policy(jp, A.alphaCycle);
grp = cs.group;
topJoint = table(P.jointNames(:), 'VariableNames', {'joint'});
for g = ["H", "PS", "GL"]
    sel = grp == g & alarmAll;
    topJoint.(g) = accumarray(topAll(sel), 1, [6 1]);
end
alarmRate = table(["H"; "PS"; "GL"], arrayfun(@(g) mean(alarmAll(grp == g)), ["H"; "PS"; "GL"]), ...
    'VariableNames', {'group', 'alarmRate'});

r0 = main(main.policy == "joint_cost", :); rp = main(main.policy == "paper_Omega", :);
fprintf(['s7: r = %d, hold-out cost per cycle: paper Omega %.2f, joint_cost %.2f (sens %.2f, spec %.2f), ', ...
    'never alarm %.2f | joint_cost q* = %.3f\n'], P.costRatio, rp.cost_ho, r0.cost_ho, r0.sensitivity_ho, ...
    r0.specificity_ho, prior * P.costRatio, jp.q);
fj = pairTests(1, :);
fprintf('s7: same %.0f%% false-alarm budget, per-joint vs one threshold: sensitivity %+.2f [%.2f, %.2f], p = %.3g\n', ...
    100 * P.faTarget, fj.dSens, fj.dSens_lo, fj.dSens_hi, fj.p_sens);
fprintf('s7: first joint to inspect for PS alarms: %s\n', ...
    strjoin(compose('%s %d', string(P.jointNames(:)), topJoint.PS), ', '));

W = struct('policies', policies, 'costRatios', rs, 'prior', prior, 'summary', summary, 'main', main, ...
    'trivial', trivial, 'cvVals', cvVals, 'hoVals', hoVals, 'hoTop', hoTop, 'hoY', y(te), ...
    'thresholds', thresholds, 'jointPolicy', jp, 'topJoint', topJoint, 'alarmRate', alarmRate, ...
    'pairTests', pairTests);
save(fullfile(P.paths.results, 'alarm_policy.mat'), '-struct', 'W');
writetable(summary, fullfile(P.paths.results, 'alarm_policies.csv'));
writetable(main, fullfile(P.paths.results, 'alarm_policies_main.csv'));
writetable(pairTests, fullfile(P.paths.results, 'alarm_pair_tests.csv'));
writetable(thresholds, fullfile(P.paths.results, 'alarm_thresholds.csv'));
writetable(topJoint, fullfile(P.paths.results, 'alarm_top_joint.csv'));
plot_alarm(W, P, a, y);
end

%% ------------------------------------------------------------- policies
function pol = fit_policy(name, a, y, ctx)
% Returns one policy per cost ratio in ctx.rs (identical when r is not used).
P = ctx.P; nR = numel(ctx.rs);
base = struct('kind', 'threshold', 'theta', [], 'q', NaN, 'model', [], 'cut', NaN);
pol = repmat(base, 1, nR);
switch name
    case "paper_Omega"
        [pol.theta] = deal(repmat(P.Omega, 1, size(a, 2)));
    case {"global_fa", "global_cost", "joint_fa", "joint_cost"}
        h = a(y == 0, :);
        if startsWith(name, "global")
            Q = arrayfun(@(q) ctx.H5.quantile(max(h, [], 2), q), ctx.qGrid(:)) * ones(1, size(a, 2));
        else
            Q = cell2mat(arrayfun(@(q) arrayfun(@(j) ctx.H5.quantile(h(:, j), q), 1:size(a, 2)), ...
                ctx.qGrid(:), 'UniformOutput', false));
        end
        sens = zeros(numel(ctx.qGrid), 1); fpr = sens;
        for i = 1:numel(ctx.qGrid)
            al = any(a >= Q(i, :), 2);
            sens(i) = mean(al(y == 1)); fpr(i) = mean(al(y == 0));
        end
        for k = 1:nR
            if endsWith(name, "fa")
                i = find(fpr <= P.faTarget, 1);               % lowest thresholds meeting the target
                if isempty(i), [~, i] = min(fpr); end          % small training sets: closest to it
            else
                [~, i] = min(ctx.prior * ctx.rs(k) * (1 - sens) + (1 - ctx.prior) * fpr);
            end
            pol(k).theta = Q(i, :); pol(k).q = ctx.qGrid(i);
        end
    case "logit_cost"
        X = log(a);
        fold = ctx.H5.folds(y, 5, P.seed);
        oof = NaN(size(y));
        for f = 1:5
            te = fold == f;
            m = ctx.H5.fit(X(~te, :), y(~te), ctx.H5.weights(y(~te)), 1e-2);
            oof(te) = ctx.H5.predict(m, X(te, :));
        end
        mdl = ctx.H5.fit(X, y, ctx.H5.weights(y), 1e-2);
        cuts = [unique(oof); Inf];
        sens = arrayfun(@(c) mean(oof(y == 1) >= c), cuts);
        fpr = arrayfun(@(c) mean(oof(y == 0) >= c), cuts);
        for k = 1:nR
            [~, i] = min(ctx.prior * ctx.rs(k) * (1 - sens) + (1 - ctx.prior) * fpr);
            pol(k).kind = 'logit'; pol(k).model = mdl; pol(k).cut = cuts(i);
        end
end
end

function [alarm, top] = apply_policy(pol, a)
% alarm per cycle and the joint that drives it (largest alpha_j / theta_j,
% or largest contribution beta_j * z_j for the logistic model).
if pol.kind == "logit"
    X = log(a);
    z = pol.model.beta(1) + ((X - pol.model.mu) ./ pol.model.sd) * pol.model.beta(2:end);
    alarm = 1 ./ (1 + exp(-z)) >= pol.cut;
    [~, top] = max(((X - pol.model.mu) ./ pol.model.sd) .* pol.model.beta(2:end)', [], 2);
else
    alarm = any(a >= pol.theta, 2);
    [~, top] = max(a ./ pol.theta, [], 2);
end
end

function v = evaluate(y, alarm, r, prior)
sens = mean(alarm(y == 1)); spec = mean(~alarm(y == 0));
v = [sens, spec, (sens + spec) / 2, prior * r * (1 - sens) + (1 - prior) * (1 - spec)];
end

function T = bootstrap_pairs(pairs, names, y, alarm, r, prior, B, seed)
% Paired bootstrap of the test cycles (stratified by class). For each pair
% (A, B): differences A - B of sensitivity, specificity and cost, 95 %
% percentile CI and two-sided p-value (floored at 1/B).
rs = RandStream('twister', 'Seed', seed);
i1 = find(y == 1); i0 = find(y == 0);
nPair = size(pairs, 1);
ia = arrayfun(@(k) find(names == pairs(k, 1)), 1:nPair);
ib = arrayfun(@(k) find(names == pairs(k, 2)), 1:nPair);
stat = @(s1, s0) [mean(alarm(s1, :), 1); 1 - mean(alarm(s0, :), 1)];
d = zeros(B, nPair, 3);
for b = 1:B
    S = stat(i1(randi(rs, numel(i1), numel(i1), 1)), i0(randi(rs, numel(i0), numel(i0), 1)));
    c = prior * r * (1 - S(1, :)) + (1 - prior) * (1 - S(2, :));
    d(b, :, :) = cat(3, S(1, ia) - S(1, ib), S(2, ia) - S(2, ib), c(ia) - c(ib));
end
S = stat(i1, i0);
c = prior * r * (1 - S(1, :)) + (1 - prior) * (1 - S(2, :));
obs = [S(1, ia) - S(1, ib); S(2, ia) - S(2, ib); c(ia) - c(ib)]';
T = table(pairs(:, 1), pairs(:, 2), 'VariableNames', {'A', 'B'});
lab = ["Sens", "Spec", "Cost"];
for m = 1:3
    x = sort(d(:, :, m), 1);
    T.("d" + lab(m)) = obs(:, m);
    T.("d" + lab(m) + "_lo") = x(max(1, round(0.025 * B)), :)';
    T.("d" + lab(m) + "_hi") = x(round(0.975 * B), :)';
    T.("p_" + lower(lab(m))) = max(1 / B, min(1, 2 * min(mean(d(:, :, m) <= 0, 1), mean(d(:, :, m) >= 0, 1))))';
end
end

%% --------------------------------------------------------------- figures
function plot_alarm(W, P, a, y)
fig = P.paths.figures;
% 1. Cost against the cost ratio, CV and hold-out
f = figure('Visible', 'off', 'Position', [0 0 1100 450]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact');
style = {'k-o', '-s', '-^', '--s', '-d', ':x'};
titles = ["Cross-validation", "Temporal hold-out (session 1 \rightarrow 2)"];
for panel = 1:2
    ax = nexttile(tl); hold(ax, 'on');
    for p = 1:numel(W.policies)
        if panel == 1
            c = squeeze(mean(W.cvVals(:, p, :, 4), 1));
        else
            c = squeeze(W.hoVals(p, :, 4));
        end
        plot(ax, W.costRatios, c, style{p}, 'LineWidth', 1.6, 'DisplayName', strrep(W.policies(p), '_', '\_'));
    end
    plot(ax, W.costRatios, min(W.trivial.cost_neverAlarm, W.trivial.cost_alwaysAlarm), 'Color', [0.6 0.6 0.6], ...
        'LineWidth', 3, 'DisplayName', 'best trivial (never / always)');
    set(ax, 'XScale', 'log', 'XTick', W.costRatios, 'YScale', 'log'); grid(ax, 'on');
    xlabel(ax, 'cost ratio r = C_{miss} / C_{false alarm}');
    ylabel(ax, 'expected cost per cycle [false-alarm units]');
    title(ax, titles(panel));
    xline(ax, P.costRatio, 'k:', 'HandleVisibility', 'off');
    if panel == 1, legend(ax, 'Location', 'northwest'); end
end
save_fig(f, fig, 's7_cost_curves.png');

% 2. Per-joint thresholds against the healthy and PS distributions
f = figure('Visible', 'off', 'Position', [0 0 1100 450]);
ax = axes(f); hold(ax, 'on');
g = categorical(repmat(P.jointNames(:)', numel(y), 1), P.jointNames);
cls = categorical(repmat(y, 1, 6), [0 1], {'H', 'PS'});
boxchart(ax, g(:), a(:), 'GroupByColor', cls(:), 'MarkerStyle', '.');
for j = 1:6
    plot(ax, j + [-0.4 0.4], W.thresholds.theta_joint_cost(j) * [1 1], 'r-', 'LineWidth', 2.2, ...
        'HandleVisibility', 'off');
end
plot(ax, NaN, NaN, 'r-', 'LineWidth', 2.2, 'DisplayName', sprintf('\\theta_j joint\\_cost (r = %d)', P.costRatio));
yline(ax, P.Omega, 'k--', 'LineWidth', 1.5, 'DisplayName', '\Omega (paper)');
set(ax, 'YScale', 'log'); grid(ax, 'on'); legend(ax, 'Location', 'northwest');
ylabel(ax, '\alpha per cycle (log scale)');
title(ax, 'Per-joint alarm thresholds learned from the healthy cycles (all data)');
save_fig(f, fig, 's7_joint_thresholds.png');
end

function save_fig(f, figDir, name)
exportgraphics(f, fullfile(figDir, name), 'Resolution', 120);
close(f);
end
