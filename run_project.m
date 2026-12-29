function varargout = run_project(action, label)
%RUN_PROJECT Run the whole UR3 predictive-maintenance project (press Run / F5).
%   run_project()                  stages s1 -> s7, everything saved in results/,
%                                  then opens the Simulink model and the GUI
%   run_project('nodisplay')       stages s1 -> s7 only (no windows)
%   run_project('backup', 'label') zip the project's own files into backup/
%
%   s1_data      load, clean, split into cycles, EDA
%   s2_target    estimator of the target current y (kNN vs OLS)
%   s3_alpha     joint stress alpha computed by the Simulink model (eq.1-4)
%   s4_stats     H vs PS tests, bootstrap CIs, validity and sensitivity checks
%   s5_classify  H vs PS benchmark: 9 standard models x 4 feature sets, nested CV, hold-out,
%                tests (runs stages/s5_benchmark.py in the project .venv: scikit-learn)
%   s6_rul       knowledge-based EoL/RUL model of the paper + L10 baseline
%   s7_alarm     alarm policies: per-joint, cost-optimal thresholds on alpha
%   Windows opened at the end:
%     Simulink  simulink/ur3_joint_stress.slx with one PS cycle loaded -> press Run, open the Scope
%     GUI       variable 'app' in the base workspace -> pick a cycle, Reset to cycle, Start
%   Checks:     runtests('tests')   (includes the Python tests and the s4 cross-check with SciPy)
%   Python:     once, in the project folder:  python -m venv .venv
%               .venv\Scripts\pip install -r requirements.txt

P = ur3_params();
if nargin < 1, action = "display"; end
if action == "backup"
    if nargin < 2, label = 'manual'; end
    zipFile = backup(P, label);
    if nargout > 0, varargout{1} = zipFile; end
    return
end

tStart = tic;
delete(fullfile(P.paths.figures, '*.png'));          % no stale figures
D = s1_data(P);
G = s2_target(P, D);
A = s3_alpha(P, D, G);
S = s4_stats(P, D, A);
C = s5_classify(P, D, A);
R = s6_rul(P, D, A);
W = s7_alarm(P, D, A);
results = struct('data', D, 'target', G, 'alpha', A, 'stats', S, 'classification', C, 'rul', R, 'alarm', W);
fprintf('run_project: done in %.0f s — results in %s\n', toc(tStart), P.paths.results);
if nargout > 0, varargout{1} = results; end

if action ~= "nodisplay"
    build_ur3_model('inputs');                         % one PS cycle for the Run button
    open_system(fullfile(P.paths.root, 'simulink', 'ur3_joint_stress.slx'));
    app = ur3_condition_monitoring();
    assignin('base', 'app', app);
    fprintf(['Opened: Simulink model (press Run, then double-click the Scope) and the GUI ', ...
        '(pick a cycle -> Reset to cycle -> Start).\n']);
end
end

function zipFile = backup(P, label)
stamp = string(datetime('now', 'Format', 'yyyyMMdd_HHmm'));
zipFile = fullfile(P.paths.backup, sprintf('%s_%s.zip', stamp, label));
items = {'run_project.m', 'ur3_params.m', 'requirements.txt', 'stages', 'simulink', 'gui', 'tests'};
res = [dir(fullfile(P.paths.results, '*.mat')); dir(fullfile(P.paths.results, '*.csv'))];
items = [items, strcat('results', filesep, {res.name})];
items = items(cellfun(@(p) isfile(fullfile(P.paths.root, p)) || isfolder(fullfile(P.paths.root, p)), items));
zip(zipFile, items, P.paths.root);
fprintf('Backup written: %s\n', zipFile);
end
