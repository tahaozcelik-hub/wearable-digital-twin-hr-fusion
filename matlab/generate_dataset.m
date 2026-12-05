function generate_dataset(subj_ids, n_rec, outdir, chunk, cal, ovr)
%GENERATE_DATASET  Simulate records for virtual subjects in parallel (parsim).
%
%   generate_dataset(1:4, 2, 'data/sim_test')    small test run
%
%   Each record is one MAT file (v7), sim_sXXXX_rYY.mat, with the fields
%   ppg, ecg, acc, eda, temp, fs, lab, ref, subj, scen and P (see collect_record).
%   The record identity (subject, repeat) sets every random seed, so the output is reproducible.
%   Existing files are skipped, so an interrupted run can be resumed.
%
%   chunk   records per parsim call (default 48)
%   cal     struct of fields that replace P.cal (calibration trials)
%   ovr     struct of conditions that replace single factors. The random streams do not change:
%           for the same (subject, repeat), physiology and motion are identical.
%     fitz        Fitzpatrick skin type (1-6)
%     pi_k        perfusion index factor
%     strap_k     strap looseness: factor on motion artefact, optical coupling and light leakage
%     amb         [ambient photocurrent (A), flicker depth]
%     idc         DC photocurrent target (A), sets the LED power budget
%     legacy_ppg  use the earlier optical front-end values (see device_params)
%     legacy_ecg  use the earlier ECG front-end values (see device_params)

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if nargin < 3 || isempty(outdir), outdir = fullfile(root, 'data', 'sim_train'); end
if nargin < 4 || isempty(chunk), chunk = 48; end
P0 = device_params();
if nargin >= 5 && ~isempty(cal)
    fn = fieldnames(cal);
    for i = 1:numel(fn), P0.cal.(fn{i}) = cal.(fn{i}); end
end
if nargin < 6, ovr = struct(); end
if isfield(ovr, 'idc'), P0.ppg.Idc_target = ovr.idc; end
if isfield(ovr, 'legacy_ppg') && ovr.legacy_ppg
    P0.ppg.in_afe = 25e-12;  P0.ppg.idark = 1e-9;  P0.ppg.alc_eps = 1e-3;
end
if isfield(ovr, 'legacy_ecg') && ovr.legacy_ecg
    P0.ecg.en = 130e-9;  P0.ecg.Vdc_max = 0.3;
end
if isfield(ovr, 'amb'), P0.ovr.amb_level = ovr.amb; end
if ~exist(outdir, 'dir'), mkdir(outdir); end
addpath(here);
mdl = 'wearable_twin';
if ~exist(fullfile(here, [mdl '.slx']), 'file'), build_wearable_twin(); end
load_system(fullfile(here, [mdl '.slx']));

[sg, rg] = ndgrid(subj_ids(:), 1:n_rec);
jobs = [sg(:), rg(:)];
fname = @(j) fullfile(outdir, sprintf('sim_s%04d_r%02d.mat', jobs(j,1), jobs(j,2)));
todo = find(~arrayfun(@(j) exist(fname(j), 'file') == 2, 1:size(jobs,1)));
fprintf('%d records requested, %d to generate -> %s\n', size(jobs,1), numel(todo), outdir);

t0 = tic;  n_done = 0;  T_tot = 0;
for c = 1:chunk:numel(todo)
    idx = todo(c:min(c+chunk-1, numel(todo)));
    n = numel(idx);
    in = repmat(Simulink.SimulationInput(mdl), 1, n);
    meta = cell(1, n);
    for i = 1:n
        s = jobs(idx(i),1);  r = jobs(idx(i),2);
        seed = 1000*s + r;
        subj = override_subject(make_subject(s), ovr);
        scen = make_scenario('random', seed);
        P = derive_params(apply_subject(P0, subj, seed));
        S = gen_physiology(subj, scen, P, seed);
        [in(i), P] = make_siminput(mdl, P, S);
        S = rmfield(S, {'pulse', 'acc', 'amb', 'ecg', 'ecg_art', 'dir', 'kc'});
        meta{i} = struct('P', P, 'S', S, 'subj', subj, 'scen', scen);
    end

    out = parsim(in, 'ShowProgress', 'off', 'TransferBaseWorkspaceVariables', 'off');

    for i = 1:n
        if ~isempty(out(i).ErrorMessage)
            warning('Record skipped (%s): %s', fname(idx(i)), out(i).ErrorMessage);
            continue;
        end
        m = meta{i};
        rec = collect_record(out(i), m.P, m.S, m.subj, m.scen); %#ok<NASGU>
        save(fname(idx(i)), '-struct', 'rec', '-v7');
        n_done = n_done + 1;  T_tot = T_tot + m.S.T;
    end
    fprintf('  %d/%d records | %.1f h of signal | %.0f s elapsed\n', n_done, numel(todo), T_tot/3600, toc(t0));
end
fprintf('Done: %d records, %.2f h of signal, %.0f s.\n', n_done, T_tot/3600, toc(t0));
end


function subj = override_subject(subj, ovr)
if isfield(ovr, 'fitz')
    fm = [0.02 0.04 0.08 0.14 0.25 0.38];
    subj.f_mel = fm(ovr.fitz) * subj.f_mel / fm(subj.fitz);      % keeps the subject's own deviation
    subj.fitz  = ovr.fitz;
end
if isfield(ovr, 'pi_k')
    subj.pi_green = ovr.pi_k * subj.pi_green;
    subj.pi_ir    = ovr.pi_k * subj.pi_ir;
end
if isfield(ovr, 'strap_k')
    subj.art_k      = ovr.strap_k * subj.art_k;
    subj.mech.kc    = ovr.strap_k * subj.mech.kc;
    subj.mech.kleak = ovr.strap_k * subj.mech.kleak;
end
end
