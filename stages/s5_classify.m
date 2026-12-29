function C = s5_classify(P, D, A)
%S5_CLASSIFY Stage 5 — is alpha worth computing? H vs PS cycles (RQ3).
%   C = s5_classify(P, D, A)   (inputs loaded from results/ when omitted)
%   MATLAB part:
%     1. writes results/s5_input.csv: per cycle the group, session, raw
%        features (mean |current|, mean temperature per joint), log alpha,
%        the paper's rule (any alpha >= Omega) and the outer CV folds
%        (stratified, P.cvRepeats x P.cvFolds; the same folds as s7)
%     2. runs the Python benchmark stages/s5_benchmark.py (scikit-learn):
%        logistic regression, k-NN, SVM, decision tree, random forest,
%        gradient boosting, MLP, naive Bayes and Isolation Forest on four
%        feature sets, every model tuned by nested CV (first P.s5Repeats
%        repetitions of the folds x P.cvFolds), CV + temporal
%        hold-out, Nadeau-Bengio / DeLong tests with Holm correction
%        -> classification_compare.csv, s5_model_comparison.png
%     3. full-data logistic regression on log alpha (IRLS): coefficients,
%        SE, p, odds ratios, AIC/BIC of raw / alpha / both, mean P(PS) of
%        the GL cycles -> classification_coef.csv, classification_aic_bic.csv
%   Saves results/classification.mat.
%
%   H = s5_classify('helpers') returns H.fit(X, y, w, lambda), H.predict(model, X),
%   H.auc(y, score), H.quantile(x, p), H.folds(y, K, seed), H.weights(y) (used by s7).

if nargin >= 1 && (ischar(P) || isstring(P)) && P == "helpers"
    C = struct('fit', @logit_fit, 'predict', @logit_predict, 'auc', @auc_rank, ...
        'quantile', @quantile_lin, 'folds', @stratified_folds, 'weights', @balanced_weights);
    return
end
if nargin < 1, P = ur3_params(); end
if nargin < 2, D = load(fullfile(P.paths.results, 'ur3_clean.mat')); end
if nargin < 3, A = load(fullfile(P.paths.results, 'alpha_per_cycle.mat')); end
cs = D.cycleSummary;
use = cs.group ~= "GL";
y = double(cs.group(use) == "PS");
Xalpha = log(A.alphaCycle);
Xraw = [cs.meanAbsCurrent, cs.meanTemp];
J = P.jointNames;

%% 1. Input of the Python benchmark (folds made here, shared with s7)
folds = zeros(height(cs), P.cvRepeats);
for rep = 1:P.cvRepeats
    folds(use, rep) = stratified_folds(y, P.cvFolds, P.seed + rep);
end
yAll = NaN(height(cs), 1); yAll(use) = y;
T = table((1:height(cs))', string(cs.group), cs.session, yAll, 'VariableNames', {'cycle', 'group', 'session', 'y'});
T = [T, array2table([cs.meanAbsCurrent, cs.meanTemp, Xalpha], 'VariableNames', ...
    cellstr([strcat("meanAbsI_", J), strcat("meanT_", J), strcat("logAlpha_", J)]))];
T.rule = double(any(A.alphaCycle >= P.Omega, 2));
T = [T, array2table(folds, 'VariableNames', cellstr(compose("fold_r%02d", 1:P.cvRepeats)))];
writetable(T, fullfile(P.paths.results, 's5_input.csv'));

%% 2. Python benchmark (scikit-learn)
script = fullfile(P.paths.root, 'stages', 's5_benchmark.py');
if ~isfile(P.python)
    error('s5:python', ['Python venv not found (%s). Create it once in the project folder:\n', ...
        '  python -m venv .venv\n  .venv\\Scripts\\pip install -r requirements.txt'], P.python);
end
[status, out] = system(sprintf('"%s" "%s" "%s" %d', P.python, script, P.paths.results, P.s5Repeats));
fprintf('%s', out);
if status ~= 0, error('s5:python', 's5_benchmark.py failed (exit %d)', status); end
compare = readtable(fullfile(P.paths.results, 'classification_compare.csv'), 'TextType', 'string');

%% 3. Full-data fits: inference and AIC/BIC (unweighted, no penalty)
featureSets = struct( ...
    'raw',   struct('X', Xraw, 'names', {[strcat("meanAbsI_", J), strcat("meanT_", J)]}), ...
    'alpha', struct('X', Xalpha, 'names', {strcat("logAlpha_", J)}), ...
    'both',  struct('X', [Xalpha, Xraw], 'names', {[strcat("logAlpha_", J), strcat("meanAbsI_", J), strcat("meanT_", J)]}));
icTable = table();
for name = string(fieldnames(featureSets))'
    fs = featureSets.(name);
    [mdl, info] = logit_fit(fs.X(use, :), y, ones(size(y)), 0);
    k = numel(mdl.beta);
    icTable = [icTable; table("logit_" + name, k, info.logLik, -2 * info.logLik + 2 * k, ...
        -2 * info.logLik + k * log(numel(y)), 'VariableNames', {'model', 'nParams', 'logLik', 'AIC', 'BIC'})]; %#ok<AGROW>
    if name == "alpha"
        z = mdl.beta ./ info.se;
        coefTable = table(["intercept"; fs.names(:)], mdl.beta, info.se, z, erfc(abs(z) / sqrt(2)), ...
            exp(mdl.beta), 'VariableNames', {'term', 'beta_perSD', 'SE', 'z', 'p', 'oddsRatio_perSD'});
        alphaModel = mdl;
    end
end
pGL = logit_predict(alphaModel, Xalpha(cs.group == "GL", :));
fprintf('s5: full-data logistic on log alpha — largest odds ratio %s %.1f | GL cycles mean P(PS) = %.2f\n', ...
    coefTable.term(1 + find(coefTable.oddsRatio_perSD(2:end) == max(coefTable.oddsRatio_perSD(2:end)), 1)), ...
    max(coefTable.oddsRatio_perSD(2:end)), mean(pGL));

C = struct('compare', compare, 'coef', coefTable, 'ic', icTable, 'pGL', pGL, 'y', y, 'folds', folds);
save(fullfile(P.paths.results, 'classification.mat'), '-struct', 'C');
writetable(coefTable, fullfile(P.paths.results, 'classification_coef.csv'));
writetable(icTable, fullfile(P.paths.results, 'classification_aic_bic.csv'));
plot_odds_ratios(coefTable, P);
end

%% ------------------------------------------------------ logistic (IRLS)
function [mdl, info] = logit_fit(X, y, w, lambda)
% Weighted, L2-penalised logistic regression by Newton/IRLS. Features are
% standardised with the training mean/SD (stored in the model).
mu = mean(X, 1);
sd = std(X, 0, 1); sd(sd == 0) = 1;
Z = [ones(size(X, 1), 1), (X - mu) ./ sd];
beta = zeros(size(Z, 2), 1);
R = lambda * diag([0, ones(1, size(Z, 2) - 1)]);       % intercept not penalised
for it = 1:100
    p = 1 ./ (1 + exp(-Z * beta));
    g = Z' * (w .* (y - p)) - R * beta;
    H = Z' * (Z .* (w .* p .* (1 - p))) + R;
    step = H \ g;
    beta = beta + step;
    if max(abs(step)) < 1e-9, break; end
end
p = min(max(1 ./ (1 + exp(-Z * beta)), eps), 1 - eps);
mdl = struct('beta', beta, 'mu', mu, 'sd', sd);
info = struct('iterations', it, 'logLik', sum(y .* log(p) + (1 - y) .* log(1 - p)), ...
    'se', sqrt(diag(inv(H))));
end

function p = logit_predict(mdl, X)
p = 1 ./ (1 + exp(-[ones(size(X, 1), 1), (X - mdl.mu) ./ mdl.sd] * mdl.beta));
end

function w = balanced_weights(y)
w = ones(size(y));
w(y == 1) = numel(y) / (2 * nnz(y == 1));
w(y == 0) = numel(y) / (2 * nnz(y == 0));
end

%% ------------------------------------------------------------ evaluation
function fold = stratified_folds(y, K, seed)
% Own random stream, so the global stream (Isolation Forest) is not reset.
rs = RandStream('twister', 'Seed', seed);
fold = zeros(size(y));
for c = [0 1]
    idx = find(y == c);
    idx = idx(randperm(rs, numel(idx)));
    fold(idx) = mod(0:numel(idx) - 1, K) + 1;
end
end


function a = auc_rank(y, score)
% AUC = P(score_PS > score_H) + 0.5 P(=), via average ranks.
[~, ~, r] = unique(score);
counts = accumarray(r, 1);
cum = cumsum(counts);
avgRank = cum - (counts - 1) / 2;
rk = avgRank(r);
n1 = nnz(y == 1); n0 = nnz(y == 0);
a = (sum(rk(y == 1)) - n1 * (n1 + 1) / 2) / (n1 * n0);
end

function v = quantile_lin(x, p)
% Linear-interpolation quantile (type 7), no toolbox needed.
x = sort(x(:)); n = numel(x);
h = (n - 1) * p + 1;
v = x(floor(h)) + (h - floor(h)) * (x(min(ceil(h), n)) - x(floor(h)));
end

%% --------------------------------------------------------------- figure
function plot_odds_ratios(coef, P)
f = figure('Visible', 'off', 'Position', [0 0 700 420]);
ax = axes(f); hold(ax, 'on');
c = coef(2:end, :);
lo = exp(c.beta_perSD - 1.96 * c.SE); hi = exp(c.beta_perSD + 1.96 * c.SE);
errorbar(ax, c.oddsRatio_perSD, 1:height(c), c.oddsRatio_perSD - lo, hi - c.oddsRatio_perSD, ...
    'horizontal', 'o', 'LineWidth', 1.5, 'MarkerFaceColor', 'auto');
xline(ax, 1, 'k--');
set(ax, 'YTick', 1:height(c), 'YTickLabel', strrep(c.term, '_', '\_'), 'XScale', 'log', 'YDir', 'reverse');
grid(ax, 'on'); xlabel(ax, 'odds ratio of PS per +1 SD (95% CI, log scale)');
title(ax, 'Logistic regression on log \alpha (full data)');
exportgraphics(f, fullfile(P.paths.figures, 's5_odds_ratios.png'), 'Resolution', 120);
close(f);
end
