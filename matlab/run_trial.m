function rec = run_trial()
%RUN_TRIAL  End-to-end check with one virtual subject: physiology, device model, record and report.
%   Output: data/trial/trial_subj001.mat

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here);
mdl = 'wearable_twin';
if ~exist(fullfile(here, [mdl '.slx']), 'file'), build_wearable_twin(); end
load_system(fullfile(here, [mdl '.slx']));

subj = make_subject(1);
scen = make_scenario('trial');
P    = derive_params(apply_subject(device_params(), subj, 1));

tic;  S = gen_physiology(subj, scen, P, 101);  t_gen = toc;
[in, P] = make_siminput(mdl, P, S);
tic;  out = sim(in);  t_sim = toc;
rec = collect_record(out, P, S, subj, scen);

outdir = fullfile(root, 'data', 'trial');
if ~exist(outdir, 'dir'), mkdir(outdir); end
save(fullfile(outdir, 'trial_subj001.mat'), '-struct', 'rec', '-v7');

fprintf('\nRecord length %.0f s | physiology %.2f s | Simulink %.2f s\n', S.T, t_gen, t_sim);
report_trial(rec);
end
