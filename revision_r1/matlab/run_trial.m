function rec = run_trial()
%RUN_TRIAL  Tek sanal denek icin uctan uca deneme: fizyoloji -> Simulink cihaz ikizi -> kayit + rapor.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here);
mdl = 'wearable_twin';
slx = dir(fullfile(here, [mdl '.slx']));  src = dir(fullfile(here, 'build_wearable_twin.m'));
if isempty(slx) || slx.datenum < src.datenum, build_wearable_twin(); end   % kurucu betik degistiyse yeniden kur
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

fprintf('\nKayit suresi %.0f s | fizyoloji uretimi %.2f s | Simulink %.2f s\n', S.T, t_gen, t_sim);
report_trial(rec, fullfile(root, 'figures'));
end
