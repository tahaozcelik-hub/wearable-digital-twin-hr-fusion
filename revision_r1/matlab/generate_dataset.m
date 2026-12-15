function generate_dataset(subj_ids, n_rec, outdir, chunk, cal, ovr)
%GENERATE_DATASET  Sanal denekler icin toplu kayit uretimi (parsim ile paralel).
%
%   generate_dataset(1:200, 12)                 200 denek x 12 rastgele senaryo
%   generate_dataset(1:4, 2, 'D:\...\sim_test') kucuk deneme
%
%   Her kayit ayri bir .mat (v7) dosyasidir: sim_sXXXX_rYY.mat
%     ppg (Nx3 int32), ecg (int32), acc (Nx3 int16), eda (int32), temp (int16), fs, lab, ref, subj, scen, P
%   Kayit kimligi (denek, tekrar) tum rastgele tohumlari belirler; uretim tekrarlanabilirdir.
%   Var olan dosyalar atlanir, yani yarida kesilen uretim kaldigi yerden surer.
%
%   ovr (istege bagli): dayaniklilik taramasi icin tek tek ezilen kosullar (bkz. run_robustness.m). Rastgele sayi
%   akislarini degistirmez; ayni (denek, tekrar) icin fizyoloji ve hareket birebir aynidir, yalniz kosul degisir.
%     fitz      Fitzpatrick deri tipi (1-6)            pi_k   perfuzyon indeksi carpani
%     strap_k   kayis gevsekligi: hareket artefakti, optik kuplaj ve isik sizintisi carpani
%     oldp      true ise veri sayfasi dogrulamasindan onceki PPG on-uc gurultu degerleri kullanilir
%     amb       [ortam isigi fotoakimi (A), 100 Hz kirpisma derinligi]    idc    AGC DC fotoakim hedefi (A) -- LED guc butcesi
%   Revizyon (1. tur) icin eklenenler:
%     noise_k   PPG on-ucunun giris-referansli elektronik gurultusunun carpani (perfuzyon ve nabiz genligi degismez)
%     decouple  true ise efor (kalp hizi rezervi orani) etkinlikten ve ivme siddetinden bagimsiz cekilir; hareket ayni kalir
%     hrmod     true ise kaynak model varyanti: dinlenim kalp hizi 8 bpm dusuk, efor disi artis parca bazinda ve daha sik

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if nargin < 3 || isempty(outdir), outdir = fullfile(root, 'data', 'sim'); end
if nargin < 4 || isempty(chunk), chunk = 48; end
P0 = device_params();
if nargin >= 5 && ~isempty(cal)                      % kalibrasyon denemeleri icin P.cal alanlarini ez
    fn = fieldnames(cal);
    for i = 1:numel(fn), P0.cal.(fn{i}) = cal.(fn{i}); end
end
if nargin < 6, ovr = struct(); end
if isfield(ovr, 'idc'), P0.ppg.Idc_target = ovr.idc; end
if isfield(ovr, 'oldp') && ovr.oldp                   % veri sayfasi dogrulamasindan onceki PPG on-uc degerleri (egitim verisi)
    P0.ppg.in_afe = 25e-12;  P0.ppg.idark = 1e-9;  P0.ppg.alc_eps = 1e-3;
end
if isfield(ovr, 'amb'), P0.ovr.amb_level = ovr.amb; end
if isfield(ovr, 'noise_k'), P0.ppg.in_afe = ovr.noise_k * P0.ppg.in_afe; end   % yalniz on-uc elektronik gurultusu
if isfield(ovr, 'decouple'), P0.ovr.decouple = ovr.decouple; end
if isfield(ovr, 'hrmod'), P0.ovr.hrmod = ovr.hrmod; end
if ~exist(outdir, 'dir'), mkdir(outdir); end
addpath(here);
mdl = 'wearable_twin';
slx = dir(fullfile(here, [mdl '.slx']));  src = dir(fullfile(here, 'build_wearable_twin.m'));
if isempty(slx) || slx.datenum < src.datenum, build_wearable_twin(); end
load_system(fullfile(here, [mdl '.slx']));

% Yapilacak isler
[sg, rg] = ndgrid(subj_ids(:), 1:n_rec);
jobs = [sg(:), rg(:)];
fname = @(j) fullfile(outdir, sprintf('sim_s%04d_r%02d.mat', jobs(j,1), jobs(j,2)));
todo = find(~arrayfun(@(j) exist(fname(j), 'file') == 2, 1:size(jobs,1)));
fprintf('%d kayit istendi, %d tanesi uretilecek -> %s\n', size(jobs,1), numel(todo), outdir);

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
        S = rmfield(S, {'pulse', 'acc', 'amb', 'ecg', 'ecg_art', 'dir', 'kc'});   % yalniz etiket/referans kalsin
        meta{i} = struct('P', P, 'S', S, 'subj', subj, 'scen', scen);
    end

    out = parsim(in, 'ShowProgress', 'off', 'TransferBaseWorkspaceVariables', 'off');

    for i = 1:n
        if ~isempty(out(i).ErrorMessage)
            warning('Kayit atlandi (%s): %s', fname(idx(i)), out(i).ErrorMessage);
            continue;
        end
        m = meta{i};
        rec = collect_record(out(i), m.P, m.S, m.subj, m.scen); %#ok<NASGU>
        save(fname(idx(i)), '-struct', 'rec', '-v7');
        n_done = n_done + 1;  T_tot = T_tot + m.S.T;
    end
    fprintf('  %d/%d kayit | %.1f saat sinyal | %.0f s gecti\n', n_done, numel(todo), T_tot/3600, toc(t0));
end
fprintf('Bitti: %d kayit, %.2f saat sinyal, %.0f s.\n', n_done, T_tot/3600, toc(t0));
end

function subj = override_subject(subj, ovr)
if isfield(ovr, 'fitz')
    fm = [0.02 0.04 0.08 0.14 0.25 0.38];
    subj.f_mel = fm(ovr.fitz) * subj.f_mel / fm(subj.fitz);      % denege ozgu sapma korunur
    subj.fitz  = ovr.fitz;
end
if isfield(ovr, 'hrmod') && ovr.hrmod
    subj.hr_rest = max(42, subj.hr_rest - 8);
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
