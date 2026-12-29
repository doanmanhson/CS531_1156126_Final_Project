function P = ur3_params()
%UR3_PARAMS All constants and folders of the project, with their source.
%   P = ur3_params() returns a struct and adds the project folders to the
%   MATLAB path. Every constant is tagged in P.source as 'paper',
%   'datasheet (verify)' or 'assumption'.
%   P.cols(T, kind) returns sensor column names of a data table:
%     kind = 'Current' | 'Temperature' | 'Speed', or omitted for all sensors.

%% Folders
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'stages'), fullfile(root, 'simulink'), ...
    fullfile(root, 'gui'), fullfile(root, 'tests'));
P.paths = struct( ...
    'root',          root, ...
    'dataset',       fullfile(root, 'Dataset', 'dataset_02052023.csv'), ...
    'results',       fullfile(root, 'results'), ...
    'figures',       fullfile(root, 'results', 'figures'), ...
    'collectedData', fullfile(root, 'collected_data'), ...
    'backup',        fullfile(root, 'backup'));
for f = string(struct2cell(P.paths))'
    if ~endsWith(f, '.csv') && ~isfolder(f), mkdir(f); end
end
% Python interpreter of the project venv (s5 benchmark, SciPy cross-check);
% create it once with:  python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
P.python = fullfile(root, '.venv', 'Scripts', 'python.exe');
P.cols = @sensor_cols;

%% Joints J0..J5 (base, shoulder, elbow, wrist1, wrist2, wrist3)
P.jointNames = {'J0','J1','J2','J3','J4','J5'};
P.vMax        = deg2rad([180 180 180 360 360 360]);   % max joint speed [rad/s]
P.tauMax      = [56 56 28 12 12 12];                  % max joint torque [Nm]
P.gearRatio   = [101 101 101 101 101 101];            % harmonic drive ratio phi
P.torqueConst = [0.125 0.125 0.125 0.0939 0.0939 0.0939];   % tau_k [Nm/A]

%% Thresholds and constants published in the paper
P.Omega     = 1.03;     % supremum Omega(alpha): early degradation (Sec. IV)
P.O         = 8.87;     % infimum O(alpha) (Sec. IV)
P.refA      = 3.453;    % eq.(6) ref = refA*exp(refB*delta) + refC
P.refB      = 0.2122;
P.refC      = 0.3795;
P.rocFactor = 1.2364;   % eq.(8) factor per 1e6 cycles (= exp(refB))
P.alphaL    = 139.02;   % alpha at L = 100 % (Sec. V-B)
P.eolRef    = 17.293;   % EoL of the reference model [million cycles]
P.L_at15M   = 0.60;     % L at the 15 millionth cycle (Sec. V-B)
P.lambda    = P.refB;   % rate of eq.(5), taken from eq.(6)
P.nSynthetic = 1500;    % synthetic points (Sec. V-D)
P.searchTol  = 1e-3;    % binary-search tolerance (Sec. V-E)
P.paperH = struct('mean', 1.45, 'median', 0.53);                 % Fig. 7(a)
% Faulty distribution F (Fig. 7a): 203 rows, mean 24.78, median 11.61.
% Lognormal with the same median and mean: mu = ln(median), sigma^2 = 2 ln(mean/median).
P.paperF = struct('mean', 24.78, 'median', 11.61, 'n', 203);
P.paperF.mu    = log(P.paperF.median);
P.paperF.sigma = sqrt(2 * log(P.paperF.mean / P.paperF.median));

%% Gearbox L10 baseline, eq.(7) — Harmonic Drive catalogue values
P.l10.Ln       = 10000;                   % nominal life [h]
P.l10.nRated   = 2000;                    % rated input speed [rpm]
P.l10.tauRated = [33 33 21 7.8 7.8 7.8];  % rated output torque [Nm]

%% Dataset and analysis settings
P.sampleTime = 1.0;      % [s] dataset is ~1 Hz (paper: 500 Hz)
P.topK       = [1 3];    % worst values averaged per cycle (1 = eq.1 max)
P.kGrid      = [3 5 10 20 40];   % kNN neighbours tried in s2
P.nBoot      = 2000;     % bootstrap resamples (s4, s6)
P.nPerm      = 10000;    % permutation-test resamples (s4)
P.psWindow   = 3;        % samples around a ProtectiveStop removed in the validity check (s4)
P.cvFolds    = 5;        % cross-validation folds (s5)
P.cvRepeats  = 20;       % repetitions of the stratified CV (s5)
P.s5Repeats  = 10;       % of these, repetitions used by the nested-CV benchmark (s5, Python)
P.seed       = 7;
P.costRatio  = 10;       % C_miss / C_false-alarm for the alarm policy (s7, assumption)
P.costRatios = [1 2 5 10 20 50];   % sensitivity of the cost ratio (s7)
P.faTarget   = 0.05;     % false-alarm rate on healthy cycles for FA-calibrated thresholds (s7)

%% Source of each value
P.source = struct( ...
    'vMax',        'datasheet (verify): UR3 technical specifications', ...
    'tauMax',      'datasheet (verify): UR3 joint sizes 56/56/28/12/12/12 Nm', ...
    'gearRatio',   'assumption: typical harmonic-drive ratio 101', ...
    'torqueConst', 'assumption: placeholder; alpha is rescaled to the paper H median', ...
    'Omega',       'paper Sec. IV', 'O', 'paper Sec. IV', ...
    'ref',         'paper eq.(6)', 'rocFactor', 'paper eq.(8)', ...
    'alphaL',      'paper Sec. V-B', 'eolRef', 'paper Sec. V-B', ...
    'costRatio',   'assumption: a missed stop costs 10 inspections; swept in s7', ...
    'nSynthetic',  'paper Sec. V-D', 'searchTol', 'paper Sec. V-E', ...
    'paperF',      'paper Fig. 7a summary; lognormal shape is an assumption', ...
    'l10',         'assumption: Harmonic Drive SHG catalogue, sizes guessed from tauMax (verify)');
end

function names = sensor_cols(T, kind)
j = 0:5;
current = compose('Current_J%d', j);
temp    = compose('Temperature_J%d', j);
speed   = compose('Speed_J%d', j);
if nargin < 2
    names = [current, temp, speed, {'Tool_current'}];
else
    switch lower(kind)
        case 'current',     names = current;
        case 'temperature', names = temp;
        case 'speed',       names = speed;
        otherwise, error('ur3_params:kind', 'Unknown sensor kind "%s".', kind);
    end
end
names = names(ismember(names, T.Properties.VariableNames));
end
