function tests = test_project
%TEST_PROJECT Checks of the whole project:  runtests('tests')
%   Run run_project() first (the tests read results/).
%   - data:      cleaning and cycle split
%   - Simulink:  hand-computed alpha, and equality with a plain MATLAB
%                reference implementation of eq.(2)-(4) on the full dataset
%   - stats:     Mann-Whitney, permutation test, bootstrap (s4 helpers)
%   - classify:  logistic regression, AUC, quantile (s5 helpers used by s7)
%   - Python:    s5 benchmark statistics and inputs, s4 vs SciPy (tests/test_python.py)
%   - alarm:     cost formula, per-joint thresholds, false-alarm budget (s7)
%   - RUL:       paper equations (s6 helpers)
%   - GUI:       replay, export, timer
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root);
P = ur3_params();
r = P.paths.results;
testCase.TestData.P = P;
testCase.TestData.D = load(fullfile(r, 'ur3_clean.mat'));
testCase.TestData.G = load(fullfile(r, 'target_current.mat'));
testCase.TestData.A = load(fullfile(r, 'alpha_per_cycle.mat'));
testCase.TestData.stats = s4_stats('helpers');
testCase.TestData.cls = s5_classify('helpers');
testCase.TestData.rul = s6_rul('helpers');
end

%% ------------------------------------------------------------------ data
function testCleanData(testCase)
D = testCase.TestData.D;
P = testCase.TestData.P;
verifyEqual(testCase, nnz(ismissing(D.data(:, P.cols(D.data)))), 0);
verifyEqual(testCase, height(D.cycleSummary), numel(unique(D.data.cycle)));
% every cycle is one contiguous run (reused ids were relabelled)
verifyEqual(testCase, nnz([true; diff(D.data.cycle) ~= 0]), height(D.cycleSummary));
verifyTrue(testCase, issorted(D.data.Timestamp));
end

%% -------------------------------------------------------------- Simulink
function testSimulinkHandComputed(testCase)
% x = [1 2 4], y = 0, v = [0 1 2], vMax = 3, K = 0.5, neutral temperature:
% s = eps*(3-|v|)*0.5 = [1.5 2 2] -> alpha(2:3) = [0.5 0]
P = testCase.TestData.P;
tv = (0:2)';
sp = struct('vMax', 3 * ones(1, 6), 'c2', zeros(1, 6), 'c3', zeros(1, 6), 'c1expC0', ones(1, 6), ...
    'K', 0.5 * ones(1, 6), 'Omega', 0.4, 'O', 10, 'stopTime', 2);
out = run_model(P, sp, [tv, repmat([1; 2; 4], 1, 6)], [tv, zeros(3, 6)], ...
    [tv, repmat([0; 1; 2], 1, 6)], [tv, 30 * ones(3, 6)]);
verifyEqual(testCase, out.s_sim(:, 1), [1.5; 2; 2], 'AbsTol', 1e-12);
verifyEqual(testCase, out.alpha_sim(2:3, :), repmat([0.5; 0], 1, 6), 'AbsTol', 1e-12);
verifyEqual(testCase, out.flag_Omega(2:3, 1), [true; false]);
end

function testSimulinkTemperatureTermEq3(testCase)
% Paper eq.(3) right-hand term (c1 e^c0 + c3 e^(c2 t))^2, hand computed:
% c1e^c0 = 0.5, c3 = 2, c2 = -0.1, t = [10 20]  ->  g = (0.5 + 2 e^-1)^2, (0.5 + 2 e^-2)^2
% With eps = 1, v = 0, vMax = 1, K = 1: s = g.
P = testCase.TestData.P;
tv = (0:1)';
sp = struct('vMax', ones(1, 6), 'c2', -0.1 * ones(1, 6), 'c3', 2 * ones(1, 6), ...
    'c1expC0', 0.5 * ones(1, 6), 'K', ones(1, 6), 'Omega', 1, 'O', 10, 'stopTime', 1);
out = run_model(P, sp, [tv, ones(2, 6)], [tv, zeros(2, 6)], [tv, zeros(2, 6)], [tv, repmat([10; 20], 1, 6)]);
g = (0.5 + 2 * exp(-0.1 * [10; 20])).^2;
verifyEqual(testCase, out.s_sim, repmat(g, 1, 6), 'AbsTol', 1e-12);
% Speed term: a higher |v| gives a smaller omega (paper: high-speed errors penalised less).
sp.c3 = zeros(1, 6); sp.c1expC0 = ones(1, 6); sp.vMax = 3 * ones(1, 6);
out = run_model(P, sp, [tv, ones(2, 6)], [tv, zeros(2, 6)], [tv, repmat([0.5; -2], 1, 6)], [tv, zeros(2, 6)]);
verifyEqual(testCase, out.s_sim(:, 1), [2.5; 1], 'AbsTol', 1e-12);
end

function testSimulinkEqualsReferenceImplementation(testCase)
% alpha saved by s3 (Simulink) vs eq.(2)-(4) written in plain MATLAB.
P = testCase.TestData.P; D = testCase.TestData.D; G = testCase.TestData.G; A = testCase.TestData.A;
T = D.data;
x = T{:, P.cols(T, 'Current')}; v = T{:, P.cols(T, 'Speed')}; t = T{:, P.cols(T, 'Temperature')};
c = G.frictionC;
eps_ = abs(x - G.Y);                                              % eq.(2)
g = (c(:, 2)' .* exp(c(:, 1)') + c(:, 4)' .* exp(c(:, 3)' .* t)).^2;   % paper eq.(3)
omega = max(P.vMax - abs(v), 0) .* g;                             % eq.(3)
s = eps_ .* omega .* (P.gearRatio .* P.torqueConst ./ P.tauMax);
alphaRef = [NaN(1, 6); abs(diff(s))];                             % eq.(4)
alphaRef([true; diff(T.cycle) ~= 0], :) = NaN;
d = max(abs(alphaRef - A.alphaRaw.series), [], 'all', 'omitnan');
testCase.log(1, sprintf('max |alpha_Simulink - alpha_reference| = %.3g', d));
verifyLessThan(testCase, d, 1e-9);
verifyEqual(testCase, isnan(alphaRef), isnan(A.alphaRaw.series));
end

function testSimulinkRunButtonInputs(testCase)
% build_ur3_model('inputs') prepares one cycle for the Run button; flags follow alpha.
P = testCase.TestData.P;
in = build_ur3_model('inputs');
out = run_model(P, in.sp, in.x_in, in.y_in, in.v_in, in.t_in);
verifyEqual(testCase, size(out.alpha_sim, 1), size(in.x_in, 1));
verifyEqual(testCase, logical(out.flag_Omega), out.alpha_sim >= P.Omega);
evalin('base', 'clear sp x_in y_in v_in t_in');
end

%% ----------------------------------------------------------------- stats
function testRanksWithTies(testCase)
[r, tc] = testCase.TestData.stats.rankTies([10 20 20 30]);
verifyEqual(testCase, r', [1 2.5 2.5 4]);
verifyEqual(testCase, tc, 6);
end

function testMannWhitney(testCase)
mw = testCase.TestData.stats.mannWhitney;
R = mw([1 2 3 4 5], [6 7 8 9 10]);
verifyEqual(testCase, R.U, 25);
verifyEqual(testCase, R.auc, 1);
verifyLessThan(testCase, R.p, 0.02);            % exact two-sided p = 2/252
R = mw([1 1 2 2], [1 1 2 2]);
verifyEqual(testCase, R.auc, 0.5);
verifyGreaterThan(testCase, R.p, 0.9);
end

function testPermutationAndBootstrap(testCase)
H = testCase.TestData.stats;
rng(5);
x = randn(40, 1);
verifyGreaterThan(testCase, H.permutation(x, x(randperm(40)), 2000, 1), 0.5);
y = 3 + randn(400, 1);
[m, ci] = H.bootCI(@(~, b) median(b), x, y, 1000, 1);
verifyTrue(testCase, ci(1) < 3 && 3 < ci(2) && ci(1) < m && m < ci(2));
end

%% -------------------------------------------------------------- classify
function testLogisticRecoversCoefficients(testCase)
H = testCase.TestData.cls;
rng(11);
X = randn(4000, 2);
y = double(rand(4000, 1) < 1 ./ (1 + exp(-(0.5 + 2 * X(:, 1) - 1 * X(:, 2)))));
mdl = H.fit(X, y, ones(4000, 1), 0);
b = mdl.beta;                                   % standardised scale -> back to raw
raw = [b(1) - sum(b(2:end)' .* mdl.mu ./ mdl.sd), (b(2:end) ./ mdl.sd')'];
verifyEqual(testCase, raw, [0.5 2 -1], 'AbsTol', 0.2);
verifyGreaterThan(testCase, H.auc(y, H.predict(mdl, X)), 0.85);
end

function testAucRank(testCase)
H = testCase.TestData.cls;
verifyEqual(testCase, H.auc([0 0 1 1]', [0.1 0.2 0.3 0.4]'), 1);
verifyEqual(testCase, H.auc([0 1 0 1]', [0.5 0.5 0.5 0.5]'), 0.5);
end

function testQuantile(testCase)
H = testCase.TestData.cls;
verifyEqual(testCase, H.quantile([4 1 3 2], 0.5), 2.5);
verifyEqual(testCase, H.quantile(1:5, 1), 5);
end

function testPythonPart(testCase)
% Python unit tests: s5 statistics (DeLong, Nadeau-Bengio, Holm), s5 inputs,
% and the hand-written s4 Mann-Whitney / AUC against scipy.stats.
P = testCase.TestData.P;
assumeTrue(testCase, isfile(P.python), 'project .venv not found');
[status, out] = system(sprintf('"%s" -m unittest discover -s "%s" -p "test_*.py"', ...
    P.python, fullfile(P.paths.root, 'tests')));
verifyEqual(testCase, status, 0, out);
end

%% ----------------------------------------------------------------- alarm
function testAlarmPolicies(testCase)
P = testCase.TestData.P;
W = load(fullfile(P.paths.results, 'alarm_policy.mat'));
S = W.summary;
c = W.prior * S.costRatio .* (1 - S.sensitivity_ho) + (1 - W.prior) * (1 - S.specificity_ho);
verifyEqual(testCase, S.cost_ho, c, 'AbsTol', 1e-12);              % cost formula
T = W.thresholds;
verifyTrue(testCase, all(T.theta_joint_fa >= T.theta_joint_cost)); % 5 % FA budget is stricter at r = 10
verifyTrue(testCase, all(T.theta_joint_fa > T.healthyMedian));
D = testCase.TestData.D; A = load(fullfile(P.paths.results, 'alpha_per_cycle.mat'));
h = A.alphaCycle(D.cycleSummary.group == "H", :);
verifyLessThanOrEqual(testCase, mean(any(h >= T.theta_joint_fa', 2)), P.faTarget + 1e-12);
verifyEqual(testCase, sum(W.topJoint{:, ["H", "PS", "GL"]}, 'all'), ...
    nnz(any(A.alphaCycle >= W.jointPolicy.theta, 2)));               % one joint per alarm
end

%% ------------------------------------------------------------------- RUL
function testReferenceReproducesPaper(testCase)
R = testCase.TestData.rul.referenceEol(testCase.TestData.P);
verifyLessThan(testCase, abs(R.relErrAlphaL), 0.01);   % alpha_L = 139.02
verifyLessThan(testCase, abs(R.relErrEol), 0.01);      % EoL = 17.293 M cycles
end

function testReferenceInverseAndRocFactor(testCase)
H = testCase.TestData.rul; P = testCase.TestData.P;
[~, d] = H.reference(H.reference(12.5, P), P, true);
verifyEqual(testCase, d, 12.5, 'AbsTol', 1e-10);
verifyEqual(testCase, P.rocFactor, exp(P.refB), 'RelTol', 1e-4);
[dd, a] = H.forwardBackward(2, 3, 2, P);
verifyEqual(testCase, dd, 0:5);
verifyEqual(testCase, a(6) / a(4), P.rocFactor^2, 'RelTol', 1e-12);
end

function testTemporalAlphaRoundTrip(testCase)
H = testCase.TestData.rul;
a = H.temporal(7.3, 0.4, 0.38, 0.2122);
verifyEqual(testCase, H.temporal(a, 0.4, 0.38, 0.2122, true), 7.3, 'AbsTol', 1e-10);
end

function testPredictRulConstantM(testCase)
H = testCase.TestData.rul; P = testCase.TestData.P;
M.eval = @(d) 50 * ones(size(d));
[eol, rul] = H.predict(0.5, 0.38, P.lambda, M, 2, P);
expected = log((50 - 0.38) / 0.5) / P.lambda;
verifyEqual(testCase, eol, expected, 'AbsTol', P.searchTol);
verifyEqual(testCase, rul, expected - 2, 'AbsTol', P.searchTol);
verifyEqual(testCase, H.accuracy(15.2, 14.7), 1 - 0.5 / 15.2, 'AbsTol', 1e-12);
end

%% ------------------------------------------------------------------- GUI
function testGuiReplayExportTimer(testCase)
app = ur3_condition_monitoring();
cleanup = onCleanup(@() delete(app));
app.resetReplay(app.CycleSummary.cycle(5));
app.stepSamples(30);
verifyEqual(testCase, app.Idx - app.StartIdx + 1, 30);
folder = app.exportCsv(tempname);
verifyNumElements(testCase, dir(fullfile(folder, 'data_motor_*.csv')), 6);
T = readtable(fullfile(folder, 'data_motor_2.csv'));
verifyEqual(testCase, height(T), 30);
verifyEqual(testCase, T.flag_Omega, double(T.alpha >= app.P.Omega & ~isnan(T.alpha)));
rmdir(fileparts(folder), 's');
app.resetReplay(app.CycleSummary.cycle(1));
app.setSpeed(20);
app.startReplay(); pause(2); app.stopReplay();
verifyGreaterThan(testCase, app.Idx - app.StartIdx + 1, 5);
app.resetReplay(app.CycleSummary.cycle(end));
app.stepSamples(1e6);
verifyEqual(testCase, app.Idx, height(app.Data));
end

%% --------------------------------------------------------------- helpers
function out = run_model(P, sp, x, y, v, t)
mdl = 'ur3_joint_stress';
load_system(fullfile(P.paths.root, 'simulink', [mdl '.slx']));
in = Simulink.SimulationInput(mdl).setModelParameter('InitFcn', '');
in = in.setVariable('sp', sp).setVariable('x_in', x).setVariable('y_in', y) ...
    .setVariable('v_in', v).setVariable('t_in', t);
out = sim(in, 'ShowProgress', 'off');
end
