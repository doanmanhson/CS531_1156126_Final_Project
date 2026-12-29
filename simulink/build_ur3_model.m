function out = build_ur3_model(mode, varargin)
%BUILD_UR3_MODEL Build and feed the Simulink model ur3_joint_stress.slx.
%   build_ur3_model()                      (re)build simulink/ur3_joint_stress.slx
%   sp = build_ur3_model('params', P, frictionC, scale)
%                                          parameter struct sp of the model
%   in = build_ur3_model('inputs', cycleId) put sp, x_in, y_in, v_in, t_in of one
%                                          cycle in the base workspace (Run button);
%                                          default = first PS cycle of session 2
%   in = build_ur3_model('inputs', 'all')  the whole dataset as one run
%
%   The model computes the joint stress of all six joints as width-6 signals
%   with built-in blocks only (1 s fixed step, paper eq.2-4):
%     eps   = |x - y|                                           (eq.2)
%     omega = max(vMax - |v|, 0) * (c1*exp(c0) + c3*exp(c2*t))^2 (eq.3)
%     s     = eps * omega * K,   K = phi*tau_k/tau_max * scale
%     alpha = |s(k) - s(k-1)|    (Unit Delay)                   (eq.4)
%   and flags alpha >= Omega and alpha >= O (Sec. IV).
%   Neutral temperature term (g = 1): c3 = 0 and c1expC0 = 1.

if nargin < 1, mode = 'build'; end
switch lower(mode)
    case 'build',  out = build_model();
    case 'params', out = model_params(varargin{:});
    case 'inputs', out = model_inputs(varargin{:});
    otherwise, error('build_ur3_model:mode', 'Unknown mode "%s".', mode);
end
end

%% ------------------------------------------------------------ parameters
function sp = model_params(P, frictionC, scale)
% frictionC rows = [c0 c1 c2 c3] per joint (paper eq.3)
if isempty(frictionC)                     % neutral temperature term g = 1
    c2 = zeros(1, 6); c3 = zeros(1, 6); c1expC0 = ones(1, 6);
else
    c2 = frictionC(:, 3)';
    c3 = frictionC(:, 4)';
    c1expC0 = (frictionC(:, 2) .* exp(frictionC(:, 1)))';
end
sp = struct('vMax', P.vMax, 'c2', c2, 'c3', c3, 'c1expC0', c1expC0, ...
    'K', P.gearRatio .* P.torqueConst ./ P.tauMax * scale, ...
    'Omega', P.Omega, 'O', P.O, 'stopTime', 0);
end

%% ---------------------------------------------------------------- inputs
function in = model_inputs(cycleId)
P = ur3_params();
r = P.paths.results;
if ~isfile(fullfile(r, 'target_current.mat'))
    error('build_ur3_model:noResults', 'Run run_project first (results/ is empty).');
end
S = load(fullfile(r, 'ur3_clean.mat'), 'data', 'cycleSummary');
G = load(fullfile(r, 'target_current.mat'), 'Y', 'frictionC');
scale = 1;
if isfile(fullfile(r, 'alpha_per_cycle.mat'))
    A = load(fullfile(r, 'alpha_per_cycle.mat'), 'alphaScale');
    scale = A.alphaScale;
end
cs = S.cycleSummary;
if nargin < 1 || isempty(cycleId)
    cycleId = cs.cycle(find(cs.group == "PS" & cs.session == 2, 1));
end
if (ischar(cycleId) || isstring(cycleId)) && cycleId == "all"
    idx = (1:height(S.data))';
    label = 'all cycles';
else
    idx = find(S.data.cycle == cycleId);
    if isempty(idx), error('build_ur3_model:cycle', 'Cycle %d not found.', cycleId); end
    label = sprintf('cycle %d (%s)', cycleId, cs.group(cs.cycle == cycleId));
end
in = signals(P, S.data(idx, :), G.Y(idx, :), G.frictionC, scale);
for f = ["sp", "x_in", "y_in", "v_in", "t_in"]
    assignin('base', f, in.(f));
end
fprintf('ur3_joint_stress inputs loaded: %s, %d samples.\n', label, numel(idx));
end

function in = signals(P, T, Y, frictionC, scale)
n = height(T);
tv = (0:n - 1)';
in.sp = model_params(P, frictionC, scale);
in.sp.stopTime = n - 1;
in.x_in = [tv, T{:, P.cols(T, 'Current')}];
in.y_in = [tv, Y];
in.v_in = [tv, T{:, P.cols(T, 'Speed')}];
in.t_in = [tv, T{:, P.cols(T, 'Temperature')}];
end

%% ----------------------------------------------------------------- build
function mdlFile = build_model()
mdl = 'ur3_joint_stress';
mdlFile = fullfile(fileparts(mfilename('fullpath')), [mdl '.slx']);
if bdIsLoaded(mdl), close_system(mdl, 0); end
if isfile(mdlFile), delete(mdlFile); end
new_system(mdl);
load_system(mdl);
set_param(mdl, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', ...
    'StartTime', '0', 'StopTime', 'sp.stopTime', 'SaveOutput', 'off', ...
    'SignalLogging', 'off', 'ReturnWorkspaceOutputs', 'on');
% Run button works on its own: load one cycle when the inputs are missing.
initCode = ['if ~(exist(''sp'',''var'') && exist(''x_in'',''var'') && exist(''y_in'',''var'') ' ...
    '&& exist(''v_in'',''var'') && exist(''t_in'',''var'')), ' ...
    'run(fullfile(fileparts(fileparts(get_param(bdroot,''FileName''))),''ur3_params.m'')); ' ...
    'build_ur3_model(''inputs''); end'];
set_param(mdl, 'InitFcn', initCode);

add = @(lib, name, pos, varargin) add_block(['simulink/' lib], [mdl '/' name], 'Position', pos, varargin{:});
col = @(c, r) [c, r, c + 70, r + 34];

names = {'x_in', 'y_in', 'v_in', 't_in'};
labels = {'actual current x', 'target current y', 'joint speed v', 'temperature t'};
for k = 1:4
    add('Sources/From Workspace', labels{k}, col(30, 40 + (k - 1) * 110), ...
        'VariableName', names{k}, 'SampleTime', '1', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value');
end
% eq.(2)
add('Math Operations/Subtract', 'x - y', col(180, 60));
add('Math Operations/Abs', 'epsilon = |x - y|', col(300, 60));
% eq.(3) speed term
add('Math Operations/Abs', '|v|', col(180, 260));
add('Sources/Constant', 'vMax', col(180, 200), 'Value', 'sp.vMax');
add('Math Operations/Subtract', 'vMax - |v|', col(300, 230));
add('Discontinuities/Saturation', 'clip at 0', col(420, 230), 'UpperLimit', 'inf', 'LowerLimit', '0');
% eq.(3) temperature term
add('Math Operations/Gain', 'c2', col(150, 370), 'Gain', 'sp.c2', 'Multiplication', 'Element-wise(K.*u)');
add('Math Operations/Math Function', 'exp', col(250, 370), 'Operator', 'exp');
add('Math Operations/Gain', 'c3', col(350, 370), 'Gain', 'sp.c3', 'Multiplication', 'Element-wise(K.*u)');
add('Math Operations/Bias', '+ c1*exp(c0)', col(450, 370), 'Bias', 'sp.c1expC0');
add('Math Operations/Math Function', 'square', col(550, 370), 'Operator', 'square');
% omega, s
add('Math Operations/Product', 'omega', col(660, 300), 'Inputs', '**');
add('Math Operations/Product', 'eps*omega', col(780, 120), 'Inputs', '**');
add('Math Operations/Gain', 'K = phi.tau_k|tau_max', col(900, 120), 'Gain', 'sp.K', ...
    'Multiplication', 'Element-wise(K.*u)');
% eq.(4)
add('Discrete/Unit Delay', 's(k-1)', col(1020, 200), 'InitialCondition', 'zeros(1,6)', 'SampleTime', '1');
add('Math Operations/Subtract', 's(k) - s(k-1)', col(1140, 120));
add('Math Operations/Abs', 'alpha', col(1260, 120));
% Sec. IV thresholds
add('Logic and Bit Operations/Compare To Constant', 'alpha >= Omega', col(1400, 220), 'relop', '>=', 'const', 'sp.Omega');
add('Logic and Bit Operations/Compare To Constant', 'alpha >= O', col(1400, 300), 'relop', '>=', 'const', 'sp.O');
% Outputs
toWs = {'alpha_sim', col(1540, 60); 's_sim', col(1020, 40); 'flag_Omega', col(1540, 220); 'flag_O', col(1540, 300)};
for k = 1:size(toWs, 1)
    add('Sinks/To Workspace', toWs{k, 1}, toWs{k, 2}, 'VariableName', toWs{k, 1}, 'SaveFormat', 'Array', 'SampleTime', '1');
end
add('Sinks/Scope', 'Scope alpha & flags', col(1540, 140), 'NumInputPorts', '3');

w = @(a, b) add_line(mdl, a, b, 'autorouting', 'smart');
links = {'actual current x/1', 'x - y/1'; 'target current y/1', 'x - y/2'; 'x - y/1', 'epsilon = |x - y|/1'; ...
    'joint speed v/1', '|v|/1'; 'vMax/1', 'vMax - |v|/1'; '|v|/1', 'vMax - |v|/2'; 'vMax - |v|/1', 'clip at 0/1'; ...
    'temperature t/1', 'c2/1'; 'c2/1', 'exp/1'; 'exp/1', 'c3/1'; 'c3/1', '+ c1*exp(c0)/1'; '+ c1*exp(c0)/1', 'square/1'; ...
    'clip at 0/1', 'omega/1'; 'square/1', 'omega/2'; 'epsilon = |x - y|/1', 'eps*omega/1'; 'omega/1', 'eps*omega/2'; ...
    'eps*omega/1', 'K = phi.tau_k|tau_max/1'; 'K = phi.tau_k|tau_max/1', 's(k) - s(k-1)/1'; ...
    'K = phi.tau_k|tau_max/1', 's(k-1)/1'; 'K = phi.tau_k|tau_max/1', 's_sim/1'; 's(k-1)/1', 's(k) - s(k-1)/2'; ...
    's(k) - s(k-1)/1', 'alpha/1'; 'alpha/1', 'alpha_sim/1'; 'alpha/1', 'alpha >= Omega/1'; 'alpha/1', 'alpha >= O/1'; ...
    'alpha/1', 'Scope alpha & flags/1'; 'alpha >= Omega/1', 'flag_Omega/1'; 'alpha >= O/1', 'flag_O/1'; ...
    'alpha >= Omega/1', 'Scope alpha & flags/2'; 'alpha >= O/1', 'Scope alpha & flags/3'};
for k = 1:size(links, 1), w(links{k, 1}, links{k, 2}); end

sig = {'epsilon = |x - y|', 'epsilon'; 'omega', 'omega'; 'K = phi.tau_k|tau_max', 's'; 'alpha', 'alpha'};
for k = 1:size(sig, 1)
    ph = get_param([mdl '/' sig{k, 1}], 'PortHandles');
    set(get_param(ph.Outport, 'Line'), 'Name', sig{k, 2});
end
note = Simulink.Annotation([mdl '/Paper eq.(2)-(4): joint stress of J0..J5 (width-6 signals), 1 s fixed step. ' ...
    'Inputs: build_ur3_model(''inputs'', cycleId) — loaded automatically when missing.']);
note.Position = [30 500 900 530];
save_system(mdl, mdlFile);
close_system(mdl, 0);
fprintf('Model saved: %s\n', mdlFile);
end
