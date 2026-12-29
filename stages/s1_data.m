function D = s1_data(P)
%S1_DATA Stage 1 — load, clean and split the UR3 dataset into cycles (+ EDA).
%   D = s1_data(P) reads Dataset/dataset_02052023.csv and returns
%     D.data         cleaned table, one row per sample (time order)
%     D.cycleSummary one row per cycle: size, duration, flags, group, session
%     D.cleanReport  what was fixed / removed (for the report)
%   Saves results/ur3_clean.mat, results/cycle_summary.csv and the EDA figures.
%
%   Data-quality fixes (all logged in cleanReport):
%     - 11 empty columns dropped, 'cycle ' -> 'cycle', Temperature_T0 -> Temperature_J0
%     - quoted timestamps parsed (ISO 8601, UTC)
%     - rows with missing sensor values removed (MCAR check in the report)
%     - cycle ids that were reused for a second, separate run are relabelled
%       (second run of id c -> 1000 + c), so every cycle is one contiguous run
%   Groups: H = no flag, PS = at least one Robot_ProtectiveStop, GL = grip_lost only.

if nargin < 1, P = ur3_params(); end
raw = load_csv(P.paths.dataset, P);
[data, rep] = clean_rows(raw, P);
[data, rep] = relabel_reused_cycles(data, rep);
cycleSummary = summarise_cycles(data, P);

fprintf('s1: rows %d -> %d (removed %d rows, %d missing cells) | reused cycle ids relabelled: %d\n', ...
    rep.rowsBefore, rep.rowsAfter, rep.rowsWithMissing, rep.missingCells, height(rep.relabelled));
fprintf('s1: %d cycles | H %d, PS %d, GL %d | sessions: %s\n', height(cycleSummary), ...
    nnz(cycleSummary.group == "H"), nnz(cycleSummary.group == "PS"), nnz(cycleSummary.group == "GL"), ...
    mat2str(accumarray(cycleSummary.session, 1)'));

D = struct('data', data, 'cycleSummary', cycleSummary, 'cleanReport', rep);
cleanReport = rep;
save(fullfile(P.paths.results, 'ur3_clean.mat'), 'data', 'cycleSummary', 'cleanReport');
writetable(splitvars(cycleSummary), fullfile(P.paths.results, 'cycle_summary.csv'));
plot_eda(data, cycleSummary, P);
end

%% ------------------------------------------------------------------ load
function T = load_csv(csvFile, P)
opts = detectImportOptions(csvFile, 'VariableNamingRule', 'preserve', 'Delimiter', ',');
opts.VariableNames = strtrim(opts.VariableNames);
keep = ~cellfun(@isempty, opts.VariableNames) & ~startsWith(opts.VariableNames, 'Var');
opts.SelectedVariableNames = opts.VariableNames(keep);
opts = setvartype(opts, {'Timestamp', 'Robot_ProtectiveStop', 'grip_lost'}, 'string');
T = readtable(csvFile, opts);
T(:, varfun(@(c) all(ismissing(c)), T, 'OutputFormat', 'uniform')) = [];
T = renamevars(T, 'Temperature_T0', 'Temperature_J0');
T.Timestamp = datetime(erase(T.Timestamp, '"'), ...
    'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z''', 'TimeZone', 'UTC');
toLogical = @(s) ismember(upper(strtrim(string(s))), ["TRUE", "1"]);
T.Robot_ProtectiveStop = toLogical(T.Robot_ProtectiveStop);
T.grip_lost = toLogical(T.grip_lost);
T = sortrows(T, 'Timestamp');
T.cycleRaw = T.cycle;
assert(~isempty(P.cols(T, 'Current')), 's1:columns', 'Sensor columns not found.');
end

%% ----------------------------------------------------------------- clean
function [T, rep] = clean_rows(T, P)
vars = P.cols(T);
miss = ismissing(T(:, vars));
rows = any(miss, 2);
rep = struct();
rep.rowsBefore      = height(T);
rep.colsKept        = width(T) - 1;               % without the helper cycleRaw
rep.missingCells    = nnz(miss);
rep.rowsWithMissing = nnz(rows);
rep.missingPerColumn = array2table(sum(miss, 1), 'VariableNames', vars);
rep.cyclesAffected  = unique(T.cycle(rows))';
% MCAR check: are missing rows more frequent in flagged cycles?
flagged = ismember(T.cycle, unique(T.cycle(T.Robot_ProtectiveStop | T.grip_lost)));
rep.missingRate_flaggedCycles = mean(rows(flagged));
rep.missingRate_otherCycles   = mean(rows(~flagged));
T(rows, :) = [];
rep.rowsAfter = height(T);
end

function [T, rep] = relabel_reused_cycles(T, rep)
starts = [true; diff(T.cycle) ~= 0];
segId = cumsum(starts);
first = T.cycle(starts);
[~, firstOcc] = unique(first, 'stable');
again = setdiff(1:numel(first), firstOcc);
rep.relabelled = table(first(again), 1000 + first(again), ...
    'VariableNames', {'cycleId', 'newIdOfSecondRun'});
for s = again
    T.cycle(segId == s) = 1000 + first(s);
end
assert(numel(unique(T.cycle)) == nnz([true; diff(T.cycle) ~= 0]), 's1:contiguous', ...
    'Every cycle must be one contiguous run.');
end

%% ------------------------------------------------------------- summarise
function S = summarise_cycles(T, P)
[ids, ~, g] = unique(T.cycle, 'stable');
n = numel(ids);
tempV = P.cols(T, 'Temperature');
curV = P.cols(T, 'Current');
startTime = T.Timestamp(accumarray(g, (1:height(T))', [], @min));
endTime   = T.Timestamp(accumarray(g, (1:height(T))', [], @max));
nProtStop = accumarray(g, T.Robot_ProtectiveStop);
nGripLost = accumarray(g, T.grip_lost);
meanTemp = zeros(n, 6);
meanAbsCurrent = zeros(n, 6);
for j = 1:6
    meanTemp(:, j) = accumarray(g, T{:, tempV{j}}, [], @mean);
    meanAbsCurrent(:, j) = accumarray(g, abs(T{:, curV{j}}), [], @mean);
end
group = repmat("H", n, 1);
group(nGripLost > 0) = "GL";
group(nProtStop > 0) = "PS";                   % PS has priority when both occur
session = cumsum([true; minutes(diff(startTime)) > 10]);   % idle gap > 10 min
S = table(ids, startTime, accumarray(g, 1), seconds(endTime - startTime), nProtStop, nGripLost, ...
    categorical(group, ["H" "PS" "GL"]), meanTemp, meanAbsCurrent, session, ...
    'VariableNames', {'cycle', 'startTime', 'nSamples', 'duration_s', 'nProtStop', 'nGripLost', ...
    'group', 'meanTemp', 'meanAbsCurrent', 'session'});
end

%% ------------------------------------------------------------------- EDA
function plot_eda(T, S, P)
fig = P.paths.figures;
curV = P.cols(T, 'Current'); tempV = P.cols(T, 'Temperature'); spdV = P.cols(T, 'Speed');
t = (1:height(T))';
ps = T.Robot_ProtectiveStop;
gap = find(seconds(diff(T.Timestamp)) > 600);
S = sortrows(S, 'startTime');

% 1. Signals of the 6 joints
f = figure('Visible', 'off', 'Position', [0 0 1400 900]);
tl = tiledlayout(f, 3, 1, 'TileSpacing', 'compact');
blocks = {curV, 'Current [A]'; tempV, 'Temperature [°C]'; spdV, 'Speed [rad/s]'};
for b = 1:3
    ax = nexttile(tl);
    plot(ax, t, T{:, blocks{b, 1}}, '.', 'MarkerSize', 3); hold(ax, 'on');
    yl = ylim(ax);
    plot(ax, t(ps), repmat(yl(2), nnz(ps), 1), 'rv', 'MarkerFaceColor', 'r', 'MarkerSize', 4);
    xline(ax, gap + 0.5, 'k--', 'session break');
    ylabel(ax, blocks{b, 2}); grid(ax, 'on');
    if b == 3, xlabel(ax, 'sample index (~1 s per sample)'); end
    if b == 1
        legend(ax, [P.jointNames, {'ProtectiveStop'}], 'Orientation', 'horizontal', 'Location', 'southoutside');
    end
end
title(tl, 'UR3 dataset — joint signals (red ▼ = ProtectiveStop rows)');
save_fig(f, fig, 'eda_timeseries.png');

% 2. Per-cycle trends (warm-up)
f = figure('Visible', 'off', 'Position', [0 0 1400 700]);
tl = tiledlayout(f, 2, 1, 'TileSpacing', 'compact');
ax = nexttile(tl); plot(ax, 1:height(S), S.meanTemp, '-'); grid(ax, 'on');
ylabel(ax, 'Mean temperature [°C]'); legend(ax, P.jointNames, 'Location', 'eastoutside');
ax = nexttile(tl); plot(ax, 1:height(S), S.meanAbsCurrent, '-'); grid(ax, 'on');
ylabel(ax, 'Mean |current| [A]'); xlabel(ax, 'cycle (time order)'); legend(ax, P.jointNames, 'Location', 'eastoutside');
title(tl, 'Per-cycle means (time order)');
save_fig(f, fig, 'eda_cycle_trends.png');

% 3. |current| by group
f = figure('Visible', 'off', 'Position', [0 0 1400 600]);
tl = tiledlayout(f, 1, 6, 'TileSpacing', 'compact');
for j = 1:6
    ax = nexttile(tl);
    boxchart(ax, S.group, S.meanAbsCurrent(:, j));
    title(ax, P.jointNames{j}); grid(ax, 'on');
    if j == 1, ylabel(ax, 'Mean |current| per cycle [A]'); end
end
title(tl, 'Mean |current| per cycle by group (H = no flag, PS = ProtectiveStop, GL = grip lost)');
save_fig(f, fig, 'eda_current_by_group.png');

% 4. Statistics: class balance per session, cycle length, correlation of per-cycle features
f = figure('Visible', 'off', 'Position', [0 0 1500 470]);
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
grp = categories(S.group);
col = [0.18 0.36 0.54; 0.75 0.22 0.17; 0.71 0.40 0.11];     % H, PS, GL
ax = nexttile(tl);
cnt = zeros(max(S.session), numel(grp));
for k = 1:numel(grp), cnt(:, k) = accumarray(S.session, S.group == grp{k}, [max(S.session) 1]); end
b = bar(ax, cnt, 'grouped');
for k = 1:numel(grp)
    b(k).FaceColor = col(k, :);
    text(ax, b(k).XEndPoints, b(k).YEndPoints + 1.5, string(cnt(:, k)), 'HorizontalAlignment', 'center', 'FontSize', 9);
end
xticklabels(ax, {'Session 1 (morning)', 'Session 2 (afternoon)'}); ylabel(ax, 'cycles');
legend(ax, grp, 'Location', 'north', 'Orientation', 'horizontal'); title(ax, '(a) Cycles per group and session'); grid(ax, 'on');
ylim(ax, [0 max(cnt(:)) * 1.32]);
ax = nexttile(tl); hold(ax, 'on');
hh = gobjects(numel(grp), 1);
for k = 1:numel(grp)
    hh(k) = histogram(ax, S.nSamples(S.group == grp{k}), 10:4:106, 'FaceColor', col(k, :), 'FaceAlpha', 0.6, 'EdgeColor', 'w');
end
xlabel(ax, 'samples per cycle (~1 s each)'); ylabel(ax, 'cycles'); legend(ax, hh, grp);
title(ax, '(b) Cycle length by group'); grid(ax, 'on');
ax = nexttile(tl);
F = [S.meanAbsCurrent, S.meanTemp];
names = [strcat("|I| ", P.jointNames), strcat("T ", P.jointNames)];
imagesc(ax, corrcoef(F), [-1 1]); colormap(ax, redblue_map()); colorbar(ax);
set(ax, 'XTick', 1:12, 'XTickLabel', names, 'YTick', 1:12, 'YTickLabel', names, 'FontSize', 8);
xtickangle(ax, 90); axis(ax, 'square');
title(ax, '(c) Correlation of per-cycle means');
save_fig(f, fig, 'eda_stats.png');
end

function m = redblue_map()
t = linspace(0, 1, 128)';
m = [[t, t, ones(128, 1)]; [ones(128, 1), flipud(t), flipud(t)]];
end

function save_fig(f, figDir, name)
exportgraphics(f, fullfile(figDir, name), 'Resolution', 120);
close(f);
end
