function focused_ultrasound_nav(mode)
%FOCUSED_ULTRASOUND_NAV  Simulation-guided focused-ultrasound navigation (2D).
%   Like the 3D Slicer demo: move the transducer, the acoustic field is
%   re-simulated straight away, and the panel reports
%     - peak intracranial pressure
%     - size of the acoustic focus (-6 dB, lateral x axial)
%     - focal point and how far it landed from the planned target
%
%   focused_ultrasound_nav          opens the interactive window (drag the sliders)
%   focused_ultrasound_nav('save')  no window: writes two PNGs to figures/ (for testing)
%
%   Physics lives in functions/fus_setup.m, fus_simulate.m, fus_metrics.m.
%   Later, fus_simulate can be swapped for k-Wave or a trained 3D cGAN.

if nargin < 1, mode = 'gui'; end
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'functions'));
S = fus_setup();

% Current settings (a struct we update when sliders move)
st.angle = 20;  st.dist = 0.095;  st.target = [0.010 0.010];  st.correct = false;

if strcmpi(mode, 'save')
    figdir = fullfile(here, '..', 'figures');
    if ~exist(figdir, 'dir'), mkdir(figdir); end
    for corr = [false true]
        st.correct = corr;
        fig = figure('Position', [100 100 1000 520], 'Visible', 'off');  theme(fig, 'light');
        ax  = axes(fig, 'Position', [0.07 0.1 0.55 0.82]);
        [m, dt] = draw(ax, S, st);
        annotation(fig, 'textbox', [0.66 0.3 0.33 0.6], 'String', report(m, st, dt), ...
                   'FontName', 'Consolas', 'FontSize', 10, 'EdgeColor', 'none');
        name = sprintf('fus_nav_%s.png', ternary(corr, 'corrected', 'uncorrected'));
        exportgraphics(fig, fullfile(figdir, name));
        close(fig);
        fprintf('skull correction %-5s: peak=%.3f  focus=%.1f x %.1f mm  error=%.1f mm  update=%.0f ms -> %s\n', ...
                mat2str(corr), m.peak, m.lateral, m.axial, m.error_mm, dt*1e3, name);
    end
    return
end

% ---------------- interactive window ----------------
fig = uifigure('Name', 'Focused ultrasound navigation', 'Position', [100 100 1050 640]);
ax  = uiaxes(fig, 'Position', [20 170 560 460]);
info = uilabel(fig, 'Position', [600 300 430 320], 'FontName', 'Consolas', ...
               'FontSize', 13, 'VerticalAlignment', 'top', 'WordWrap', 'on');

% Each slider: label, range, starting value, which setting it changes.
% ValueChangingFcn fires WHILE dragging -> live updates, like moving the probe in Slicer.
mk = @(varargin) make_slider(fig, varargin{:});
mk(130, 'Transducer angle (deg)', [-180 180], st.angle,          @(~, e) set_field('angle', e.Value));
mk(90,  'Transducer distance (mm)', [80 110], st.dist*1e3,       @(~, e) set_field('dist', e.Value/1e3));
mk(50,  'Target x (mm)', [-40 40], st.target(1)*1e3,             @(~, e) set_field('tx', e.Value/1e3));
mk(10,  'Target y (mm)', [-40 40], st.target(2)*1e3,             @(~, e) set_field('ty', e.Value/1e3));
uicheckbox(fig, 'Position', [600 60 300 24], 'Text', 'Skull phase correction', ...
           'ValueChangedFcn', @(~, e) set_field('correct', e.Value));
refresh();

    % Nested functions share the variables above (st, ax, info, S).
    function set_field(name, v)
        switch name
            case 'tx', st.target(1) = v;
            case 'ty', st.target(2) = v;
            otherwise, st.(name) = v;      % st.(name) = field chosen by a string
        end
        refresh();
    end

    function refresh()
        [m, dt] = draw(ax, S, st);
        info.Text = report(m, st, dt);
        drawnow limitrate;                 % redraw, but skip frames if we fall behind
    end
end

% ---------------- shared helpers ----------------
function [m, dt] = draw(ax, S, st)
tic;                                        % start a stopwatch
[P, ex, ey] = fus_simulate(S, st.angle, st.dist, st.target, st.correct);
m  = fus_metrics(S, P, st.angle, st.target);
dt = toc;

cla(ax);
imagesc(ax, S.gx*1e3, S.gy*1e3, 20*log10(P / m.peak), 'AlphaData', ~isnan(P));
set(ax, 'YDir', 'normal', 'Color', 'k');  axis(ax, 'equal');  axis(ax, [-80 110 -80 80]);
colormap(ax, hot);  clim(ax, [-20 0]);  cb = colorbar(ax);  cb.Label.String = 'dB re. peak';
hold(ax, 'on');
th = linspace(0, 2*pi, 300);
plot(ax, S.R_head*1e3*cos(th), S.R_head*1e3*sin(th), 'w', 'LineWidth', 0.8, 'HandleVisibility', 'off');
ri = S.skull_inner(th);
plot(ax, ri*1e3.*cos(th), ri*1e3.*sin(th), 'w', 'LineWidth', 0.8, 'HandleVisibility', 'off');
plot(ax, ex*1e3, ey*1e3, 'c-', 'LineWidth', 4, 'DisplayName', 'transducer');
plot(ax, st.target(1)*1e3, st.target(2)*1e3, 'g+', 'MarkerSize', 14, 'LineWidth', 2, 'DisplayName', 'planned target');
plot(ax, m.focus(1)*1e3, m.focus(2)*1e3, 'bx', 'MarkerSize', 12, 'LineWidth', 2, 'DisplayName', 'actual focus');
hold(ax, 'off');
xlabel(ax, 'x (mm)');  ylabel(ax, 'y (mm)');  title(ax, 'Pressure field, 2D slice');
legend(ax, 'Location', 'southwest', 'TextColor', 'w', 'Color', 'none');
end

function txt = report(m, st, dt)
txt = sprintf(['Focus report\n\n' ...
    'Peak intracranial pressure: %.3f (rel.)\n\n' ...
    'Focal size (-6 dB):\n  lateral %.1f mm x axial %.1f mm\n\n' ...
    'Focal point: (%.1f, %.1f) mm\n' ...
    'Target error: %.1f mm\n\n' ...
    'Skull correction: %s\n' ...
    'Update time: %.0f ms (~%.1f Hz)'], ...
    m.peak, m.lateral, m.axial, m.focus*1e3, m.error_mm, ...
    ternary(st.correct, 'ON', 'OFF'), dt*1e3, 1/dt);
end

function make_slider(fig, y, txt, lims, val, cb)
% A text label plus a slider on one row.
uilabel(fig, 'Position', [20 y 170 22], 'Text', txt);
uislider(fig, 'Position', [200 y+10 370 3], 'Limits', lims, 'Value', val, ...
         'ValueChangingFcn', cb, 'ValueChangedFcn', cb);
end

function out = ternary(cond, a, b)
% MATLAB has no "cond ? a : b" operator, so this small helper does the same.
if cond, out = a; else, out = b; end
end
