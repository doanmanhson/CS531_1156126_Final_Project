classdef ur3_condition_monitoring < handle
    %UR3_CONDITION_MONITORING Real-time condition-monitoring GUI for the UR3 dataset.
    %   app = ur3_condition_monitoring();   opens the GUI
    %   Layout and behaviour follow the reference app condition_monitoring_matlab_ros
    %   (digital_twin_robot repo): robot picture next to a grid of per-motor
    %   plots, Start/Stop, auto-scrolling x axis, CSV export to
    %   collected_data/yyyyMMdd_HHmmss/data_motor_k.csv, red cross on alarms.
    %   Instead of a ROS subscriber a MATLAB timer replays the dataset.
    %   Everything shown is read from results/ (stages s1-s6); nothing is retrained.
    %
    %   Programmatic use (tests / demo): app.stepSamples(n), app.startReplay,
    %   app.stopReplay, app.resetReplay(cycle), folder = app.exportCsv.

    properties (SetAccess = private)
        Fig
        Data            % cleaned data table (s1)
        Ytarget         % n-by-6 estimated target current (s2)
        Alpha           % n-by-6 scaled alpha per sample (s3, Simulink)
        CycleSummary
        RulPerCycle     % EoL implied by every cycle (s6)
        JointRul        % EoL of the current healthy state per joint (s6)
        P
        Idx = 0         % last displayed sample
        StartIdx = 1    % first sample of the current recording (for export)
        Speed = 1       % samples per second
        Window = 60     % samples visible on the x axis
        LastExport = ""
    end

    properties (Access = private)
        Timer
        Accum = 0
        TickPeriod = 0.2
        H = struct()    % graphics handles
        YLims
        LastCompleted = NaN
    end

    methods
        function app = ur3_condition_monitoring()
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            app.P = ur3_params();
            paths = app.P.paths;
            S = load(fullfile(paths.results, 'ur3_clean.mat'), 'data', 'cycleSummary');
            G = load(fullfile(paths.results, 'target_current.mat'), 'Y');
            A = load(fullfile(paths.results, 'alpha_per_cycle.mat'), 'alphaSeries');
            R = load(fullfile(paths.results, 'rul_results.mat'), 'rulPerCycle', 'jointRul');
            app.Data = S.data;
            app.CycleSummary = S.cycleSummary;
            app.Ytarget = G.Y;
            app.Alpha = A.alphaSeries;
            app.RulPerCycle = R.rulPerCycle;
            app.JointRul = R.jointRul;
            app.computeYLims();
            app.buildUi();
            app.Timer = timer('ExecutionMode', 'fixedSpacing', 'Period', app.TickPeriod, ...
                'BusyMode', 'drop', 'TimerFcn', @(~, ~) app.onTick(), 'Name', 'ur3_cm_replay');
            app.resetReplay(app.CycleSummary.cycle(1));
        end

        function delete(app)
            if ~isempty(app.Timer) && isvalid(app.Timer)
                stop(app.Timer);
                delete(app.Timer);
            end
            if ~isempty(app.Fig) && isvalid(app.Fig)
                delete(app.Fig);
            end
        end

        % ------------------------------------------------------------ control
        function startReplay(app)
            if app.Idx >= height(app.Data), return; end
            if strcmp(app.Timer.Running, 'off'), start(app.Timer); end
            app.H.lampRun.Color = [0.1 0.75 0.2];
            app.H.btnStart.Enable = 'off';
            app.H.btnStop.Enable = 'on';
        end

        function stopReplay(app)
            if strcmp(app.Timer.Running, 'on'), stop(app.Timer); end
            if isvalid(app.Fig)
                app.H.lampRun.Color = [0.6 0.6 0.6];
                app.H.btnStart.Enable = 'on';
                app.H.btnStop.Enable = 'off';
            end
        end

        function resetReplay(app, cycle)
            app.stopReplay();
            first = find(app.Data.cycle == cycle, 1);
            if isvalid(app.Fig) && isfield(app.H, 'ddCycle')
                app.H.ddCycle.Value = string(cycle);
            end
            app.StartIdx = first;
            app.Idx = first - 1;
            app.Accum = 0;
            app.LastCompleted = NaN;
            app.redraw();
        end

        function setSpeed(app, s)
            %SETSPEED Replay speed in samples per second (1, 5, 20, 50).
            app.Speed = s;
            if isvalid(app.Fig)
                app.H.ddSpeed.Value = string(s);
            end
        end

        function stepSamples(app, n)
            %STEPSAMPLES Advance the replay by n samples (used by the timer and tests).
            app.Idx = min(app.Idx + n, height(app.Data));
            app.redraw();
            if app.Idx >= height(app.Data)
                app.stopReplay();
                app.H.status.Text = app.H.status.Text + "  — end of dataset";
            end
        end

        function folder = exportCsv(app, baseFolder)
            %EXPORTCSV Save the replayed samples like save_cm_data.m of the reference app.
            if nargin < 2
                baseFolder = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'collected_data');
            end
            rows = app.StartIdx:app.Idx;
            stamp = string(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
            folder = fullfile(baseFolder, stamp);
            if ~isfolder(folder), mkdir(folder); end
            D = app.Data(rows, :);
            time = seconds(D.Timestamp - D.Timestamp(1));
            for j = 1:6
                T = table(time, D.Timestamp, D.cycle, ...
                    D{:, "Current_J" + (j - 1)}, app.Ytarget(rows, j), ...
                    D{:, "Temperature_J" + (j - 1)}, D{:, "Speed_J" + (j - 1)}, ...
                    app.Alpha(rows, j), app.Alpha(rows, j) >= app.P.Omega, app.Alpha(rows, j) >= app.P.O, ...
                    D.Robot_ProtectiveStop, D.grip_lost, ...
                    'VariableNames', {'time', 'timestamp', 'cycle', 'current', 'target_current', ...
                    'temperature', 'speed', 'alpha', 'flag_Omega', 'flag_O', 'protective_stop', 'grip_lost'});
                writetable(T, fullfile(folder, sprintf('data_motor_%d.csv', j)));
            end
            app.LastExport = string(folder);
            if isvalid(app.Fig)
                app.H.status.Text = sprintf('Exported %d samples to %s', numel(rows), folder);
            end
        end
    end

    methods (Access = private)
        function onTick(app)
            if ~isvalid(app.Fig), return; end
            app.Accum = app.Accum + app.Speed * app.TickPeriod;
            n = floor(app.Accum);
            if n >= 1
                app.Accum = app.Accum - n;
                app.stepSamples(n);
            end
        end

        function computeYLims(app)
            pad = @(lo, hi) [lo - 0.05 * (hi - lo + eps), hi + 0.05 * (hi - lo + eps)];
            app.YLims = struct('cur', zeros(6, 2), 'temp', zeros(6, 2), 'alpha', zeros(6, 2));
            for j = 1:6
                c = [app.Data{:, "Current_J" + (j - 1)}; app.Ytarget(:, j)];
                app.YLims.cur(j, :) = pad(prctile_base(c, 0.5), prctile_base(c, 99.5));
                t = app.Data{:, "Temperature_J" + (j - 1)};
                app.YLims.temp(j, :) = pad(min(t), max(t));
                a = app.Alpha(:, j);
                app.YLims.alpha(j, :) = [0, max(1.2 * app.P.Omega, prctile_base(a, 99.5))];
            end
        end

        % ------------------------------------------------------------- layout
        function buildUi(app)
            app.Fig = uifigure('Name', 'UR3 Condition Monitoring — Joint Stress α & RUL', ...
                'Position', [40 40 1680 940], 'Color', [0.97 0.97 0.98], ...
                'CloseRequestFcn', @(~, ~) app.delete());
            g = uigridlayout(app.Fig, [1 3], 'ColumnWidth', {210, '1x', 330}, 'Padding', 6, 'ColumnSpacing', 6);

            % Sidebar
            side = uipanel(g, 'Title', 'Control', 'FontWeight', 'bold');
            sg = uigridlayout(side, [13 1], 'RowHeight', {30, 30, 30, 18, 26, 18, 26, 10, 30, 10, 22, '1x', 60});
            app.H.btnStart = uibutton(sg, 'Text', '▶  Start', 'FontWeight', 'bold', ...
                'BackgroundColor', [0.85 0.95 0.85], 'ButtonPushedFcn', @(~, ~) app.startReplay());
            app.H.btnStop = uibutton(sg, 'Text', '■  Stop', 'Enable', 'off', ...
                'BackgroundColor', [0.98 0.88 0.88], 'ButtonPushedFcn', @(~, ~) app.stopReplay());
            uibutton(sg, 'Text', '↺  Reset to cycle', 'ButtonPushedFcn', ...
                @(~, ~) app.resetReplay(str2double(app.H.ddCycle.Value)));
            uilabel(sg, 'Text', 'Start cycle');
            items = compose('%d (%s)', app.CycleSummary.cycle, string(app.CycleSummary.group));
            app.H.ddCycle = uidropdown(sg, 'Items', items, 'ItemsData', string(app.CycleSummary.cycle));
            uilabel(sg, 'Text', 'Replay speed');
            app.H.ddSpeed = uidropdown(sg, 'Items', {'×1 (real time)', '×5', '×20', '×50'}, ...
                'ItemsData', {'1', '5', '20', '50'}, 'ValueChangedFcn', @(s, ~) app.setSpeed(str2double(s.Value)));
            uilabel(sg, 'Text', '');
            uibutton(sg, 'Text', '💾  Export CSV', 'ButtonPushedFcn', @(~, ~) app.exportCsv());
            uilabel(sg, 'Text', '');
            lg = uigridlayout(sg, [1 2], 'ColumnWidth', {22, '1x'}, 'Padding', 0);
            app.H.lampRun = uilamp(lg, 'Color', [0.6 0.6 0.6]);
            uilabel(lg, 'Text', 'Replay running');
            uilabel(sg, 'Text', '');
            uilabel(sg, 'Text', sprintf('Thresholds (paper Sec. IV)\nΩ = %.2f  early degradation\nO = %.2f', ...
                app.P.Omega, app.P.O), 'FontSize', 11, 'WordWrap', 'on');

            % Middle: 6 joint panels x 3 axes (current / temperature / alpha)
            mid = uigridlayout(g, [4 1], 'RowHeight', {20, '1x', '1x', 24}, 'Padding', 0, 'RowSpacing', 4);
            uilabel(mid, 'Interpreter', 'html', 'FontSize', 11, 'Text', ...
                ['Each motor: <b>current</b> (black = actual x, <font color="#1a66e6">blue dashed = target y</font>, ' ...
                '<font color="#e68000">▼ = ProtectiveStop</font>) · <b>temperature</b> · <b>joint stress α</b> ' ...
                '(<font color="red">× = α ≥ Ω</font>, dotted lines Ω and O)']);
            grid1 = uigridlayout(mid, [1 3], 'Padding', 0, 'ColumnSpacing', 4);
            grid2 = uigridlayout(mid, [1 3], 'Padding', 0, 'ColumnSpacing', 4);
            app.H.status = uilabel(mid, 'Text', '', 'FontWeight', 'bold');
            parents = {grid1, grid1, grid1, grid2, grid2, grid2};
            for j = 1:6
                pnl = uipanel(parents{j}, 'Title', sprintf('Motor %d — %s', j, app.P.jointNames{j}), 'FontWeight', 'bold');
                pg = uigridlayout(pnl, [3 1], 'Padding', 2, 'RowSpacing', 0);
                axC = app.makeAxes(pg, 'current [A]', app.YLims.cur(j, :));
                app.H.cur(j) = line(axC, NaN, NaN, 'Color', 'k', 'Marker', '.', 'LineStyle', '-');
                app.H.tgt(j) = line(axC, NaN, NaN, 'Color', [0.1 0.4 0.9], 'LineStyle', '--');
                app.H.ps(j) = line(axC, NaN, NaN, 'Color', [0.9 0.5 0], 'Marker', 'v', 'LineStyle', 'none', ...
                    'MarkerFaceColor', [0.9 0.5 0], 'MarkerSize', 4);
                axT = app.makeAxes(pg, 'temp [°C]', app.YLims.temp(j, :));
                app.H.temp(j) = line(axT, NaN, NaN, 'Color', [0.85 0.3 0.1], 'LineWidth', 1.2);
                axA = app.makeAxes(pg, '\alpha', app.YLims.alpha(j, :));
                app.H.alpha(j) = line(axA, NaN, NaN, 'Color', [0.2 0.2 0.6], 'Marker', '.', 'LineStyle', '-');
                app.H.flag(j) = line(axA, NaN, NaN, 'Color', 'r', 'Marker', 'x', 'LineStyle', 'none', ...
                    'MarkerSize', 8, 'LineWidth', 1.5);
                yline(axA, app.P.Omega, ':', 'Color', [0.9 0.6 0]);
                yline(axA, app.P.O, ':', 'Color', 'r');
                xlabel(axA, 'sample (≈ s)');
                app.H.axes(j, :) = [axC, axT, axA];
            end

            % Right: robot schematic, joint lamps, RUL table, cycle info
            right = uigridlayout(g, [4 1], 'RowHeight', {230, 190, 250, '1x'}, 'Padding', 0, 'RowSpacing', 6);
            rp = uipanel(right, 'Title', 'UR3 — joint status', 'FontWeight', 'bold');
            rg = uigridlayout(rp, [1 1], 'Padding', 2);
            app.H.robotAx = uiaxes(rg);
            app.drawRobot();

            lp = uipanel(right, 'Title', 'Joint stress α (last 10 samples)', 'FontWeight', 'bold');
            lgrid = uigridlayout(lp, [6 3], 'ColumnWidth', {24, 40, '1x'}, 'RowSpacing', 2, 'Padding', 4);
            for j = 1:6
                app.H.lamp(j) = uilamp(lgrid, 'Color', [0.6 0.6 0.6]);
                uilabel(lgrid, 'Text', app.P.jointNames{j}, 'FontWeight', 'bold');
                app.H.lampText(j) = uilabel(lgrid, 'Text', '—');
            end

            tp = uipanel(right, 'Title', 'EoL / RUL (million cycles, paper model)', 'FontWeight', 'bold');
            tg = uigridlayout(tp, [2 1], 'RowHeight', {'1x', 40}, 'Padding', 2);
            app.H.rulTable = uitable(tg, 'ColumnName', {'Joint', 'EoL (H)', 'EoL last cycle', 'Δ EoL'}, ...
                'RowName', {}, 'ColumnWidth', {45, 70, 100, 65}, ...
                'Tooltip', 'EoL (H): from the healthy cycles of session 2; EoL last cycle: from the alpha of the last finished cycle');
            uilabel(tg, 'Text', ['No cycle count in the dataset → current state taken as δ = 0, ' ...
                'so RUL = EoL (paper Sec. V-C).'], 'FontSize', 10, 'WordWrap', 'on');

            ip = uipanel(right, 'Title', 'Current cycle', 'FontWeight', 'bold');
            ig = uigridlayout(ip, [1 1], 'Padding', 4);
            app.H.info = uilabel(ig, 'Text', '', 'VerticalAlignment', 'top', 'WordWrap', 'on', 'FontSize', 12);
        end

        function ax = makeAxes(~, parent, yl, ylimits)
            ax = uiaxes(parent);
            ax.YLim = ylimits;
            ax.XGrid = 'on'; ax.YGrid = 'on';
            ax.FontSize = 8;
            ax.Toolbar.Visible = 'off';
            disableDefaultInteractivity(ax);
            ylabel(ax, yl);
            hold(ax, 'on');
        end

        function drawRobot(app)
            ax = app.H.robotAx;
            hold(ax, 'on'); axis(ax, 'equal'); axis(ax, 'off');
            % Schematic side view of a 6-joint UR arm (not to scale)
            pts = [0 0; 0 0.35; 0 0.75; 0.75 1.05; 1.35 0.80; 1.55 1.05; 1.75 0.90];
            fill(ax, [-0.35 0.35 0.25 -0.25], [-0.1 -0.1 0.05 0.05], [0.75 0.75 0.78], 'EdgeColor', 'none');
            plot(ax, pts(:, 1), pts(:, 2), '-', 'Color', [0.55 0.6 0.68], 'LineWidth', 9);
            plot(ax, pts(end, 1) + [0 0.18], pts(end, 2) + [0 -0.12], 'k-', 'LineWidth', 3);
            jointPts = pts(2:7, :);
            for j = 1:6
                app.H.robotJoint(j) = plot(ax, jointPts(j, 1), jointPts(j, 2), 'o', 'MarkerSize', 22, ...
                    'MarkerFaceColor', [0.6 0.6 0.6], 'MarkerEdgeColor', 'k', 'LineWidth', 1.2);
                text(ax, jointPts(j, 1), jointPts(j, 2), app.P.jointNames{j}, 'HorizontalAlignment', 'center', ...
                    'FontWeight', 'bold', 'FontSize', 8, 'Color', 'w');
            end
            xlim(ax, [-0.5 2.1]); ylim(ax, [-0.2 1.35]);
            text(ax, -0.45, 1.3, 'green < Ω ≤ yellow < O ≤ red', 'FontSize', 9);
        end

        % ------------------------------------------------------------- redraw
        function redraw(app)
            k = app.Idx;
            if k < app.StartIdx
                rows = [];
            else
                rows = max(app.StartIdx, k - app.Window + 1):k;
            end
            x = rows - app.StartIdx + 1;
            D = app.Data;
            for j = 1:6
                if isempty(rows)
                    set([app.H.cur(j), app.H.tgt(j), app.H.ps(j), app.H.temp(j), app.H.alpha(j), app.H.flag(j)], ...
                        'XData', NaN, 'YData', NaN);
                    continue
                end
                cur = D{rows, "Current_J" + (j - 1)};
                set(app.H.cur(j), 'XData', x, 'YData', cur);
                set(app.H.tgt(j), 'XData', x, 'YData', app.Ytarget(rows, j));
                ps = D.Robot_ProtectiveStop(rows);
                set(app.H.ps(j), 'XData', x(ps), 'YData', repmat(app.YLims.cur(j, 2), 1, nnz(ps)) * 0.92);
                tw = D{rows, "Temperature_J" + (j - 1)};
                set(app.H.temp(j), 'XData', x, 'YData', tw);
                app.H.axes(j, 2).YLim = [min(tw) - 0.5, max(tw) + 0.5];   % small drifts stay visible
                a = app.Alpha(rows, j);
                set(app.H.alpha(j), 'XData', x, 'YData', a);
                fl = a >= app.P.Omega;
                set(app.H.flag(j), 'XData', x(fl), 'YData', a(fl));
                xl = [max(1, x(end) - app.Window + 1), max(app.Window, x(end))];
                set(app.H.axes(j, :), 'XLim', xl);
            end
            app.updateRightPanel(k);
            drawnow limitrate;
        end

        function updateRightPanel(app, k)
            thr = app.P;
            green = [0.15 0.75 0.3]; yellow = [0.98 0.78 0.1]; red = [0.9 0.15 0.1];
            if k < 1 || k < app.StartIdx
                app.H.status.Text = 'Ready — press Start';
                app.H.info.Text = '';
                app.updateRulTable(NaN);
                return
            end
            recent = max(app.StartIdx, k - 9):k;
            for j = 1:6
                a = max(app.Alpha(recent, j), [], 'omitnan');
                if isempty(a) || isnan(a)
                    c = [0.6 0.6 0.6]; txt = '—';
                elseif a < thr.Omega
                    c = green; txt = sprintf('%.2f  normal', a);
                elseif a < thr.O
                    c = yellow; txt = sprintf('%.2f  ≥ Ω (early degradation)', a);
                else
                    c = red; txt = sprintf('%.2f  ≥ O', a);
                end
                app.H.lamp(j).Color = c;
                app.H.lampText(j).Text = txt;
                app.H.robotJoint(j).MarkerFaceColor = c;
            end

            cyc = app.Data.cycle(k);
            row = app.CycleSummary(app.CycleSummary.cycle == cyc, :);
            inCyc = find(app.Data.cycle == cyc);
            pos = find(inCyc == k);
            seen = app.StartIdx:k;
            nPS = numel(unique(app.Data.cycle(seen(app.Data.Robot_ProtectiveStop(seen)))));
            % Last completed cycle (for the EoL table)
            prevRows = seen(app.Data.cycle(seen) ~= cyc);
            if pos == numel(inCyc)
                app.LastCompleted = cyc;
            elseif ~isempty(prevRows)
                app.LastCompleted = app.Data.cycle(prevRows(end));
            end
            app.updateRulTable(app.LastCompleted);

            app.H.status.Text = sprintf('Sample %d / %d   |   %s UTC   |   speed ×%d', ...
                k, height(app.Data), string(app.Data.Timestamp(k), 'HH:mm:ss'), app.Speed);
            app.H.info.Text = sprintf(['Cycle %d  (sample %d of %d)\nGroup: %s   Session: %d\n' ...
                'ProtectiveStop now: %s   grip lost now: %s\nCycles with ProtectiveStop so far: %d\n' ...
                'Mean temperature: %.1f °C'], cyc, pos, numel(inCyc), string(row.group), row.session, ...
                yesno(app.Data.Robot_ProtectiveStop(k)), yesno(app.Data.grip_lost(k)), nPS, ...
                mean(app.Data{k, app.P.cols(app.Data, 'Temperature')}));
        end

        function updateRulTable(app, lastCycle)
            base = app.JointRul.eol_model;
            last = NaN(6, 1);
            if ~isnan(lastCycle)
                r = app.RulPerCycle(app.RulPerCycle.cycle == lastCycle, :);
                last = r{1, strcat("eol_", app.P.jointNames)}';
            end
            fmt = @(v) replace(compose('%.1f', v), 'NaN', '—');
            app.H.rulTable.Data = table(string(app.P.jointNames'), fmt(base), fmt(last), ...
                replace(compose('%+.1f', last - base), 'NaN', '—'));
        end
    end
end

function s = yesno(b)
if b, s = 'YES'; else, s = 'no'; end
end

function q = prctile_base(x, p)
% Percentile without the Statistics Toolbox (linear interpolation).
x = sort(x(~isnan(x)));
if isempty(x), q = 0; return; end
q = interp1(linspace(0, 100, numel(x)), x, p);
end
