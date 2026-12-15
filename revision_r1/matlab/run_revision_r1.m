function run_revision_r1(steps)
%RUN_REVISION_R1  Additional simulations for the revision (round 1).
%
%   run_revision_r1({'robust','doe','uncal','v3'})
%
%   robust : additional paired conditions (subjects 201-240 x 4 recordings) -> data/sim_robust_r1/<condition>/
%              noise2..256  electronic noise of the PPG front end only (perfusion and pulse amplitude fixed)
%              fitz*_pi*    sensitivity conditions in which the pulsatile fraction also decreases for dark skin types
%              decoupled    heart rate trajectory independent of the activity; movement equal to the nominal condition
%   doe    : design points for the recalibration of the artefact law (c1, gamma, art0) (subjects 301-330 x 4 recordings)
%            -> data/sim_calib_r1/<point>/ + design.csv
%   uncal  : training set without the artefact terms calibrated against PPG-DaLiA -> data/sim_uncal
%   v3     : training set with the source model with modified heart rate distribution -> data/sim_v3
%   half   : two training sets with (c1, gamma, art0) read from fit.csv next to design.csv -> data/sim_halfA, sim_halfB

root = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'data');
t0 = tic;
% Egitim kumesi data/sim_v2, veri sayfasi dogrulamasindan onceki PPG on-uc degerleriyle uretilmistir (bkz. device_params.m).
% Onunla karsilastirilacak tum egitim ve kalibrasyon kumeleri ayni degerlerle uretilir.
OLD = struct('oldp', true);
if any(strcmp(steps, 'check'))                       % denetim: sim_v2'nin birkac kaydi yeniden uretilir (birebir ayni olmali)
    generate_dataset(1:2, 2, fullfile(root, 'sim_check'), [], [], OLD);
end
if any(strcmp(steps, 'robust'))
    out = fullfile(root, 'sim_robust_r1');  if ~exist(out, 'dir'), mkdir(out); end
    C = { ...
     'noise2',      'noise',   2,    struct('noise_k', 2); ...
     'noise4',      'noise',   4,    struct('noise_k', 4); ...
     'noise8',      'noise',   8,    struct('noise_k', 8); ...
     'noise16',     'noise',   16,   struct('noise_k', 16); ...
     'noise64',     'noise',   64,   struct('noise_k', 64); ...
     'noise256',    'noise',   256,  struct('noise_k', 256); ...
     'fitz5_pi075', 'fitzpi',  5.75, struct('fitz', 5, 'pi_k', 0.75); ...
     'fitz6_pi075', 'fitzpi',  6.75, struct('fitz', 6, 'pi_k', 0.75); ...
     'fitz6_pi050', 'fitzpi',  6.50, struct('fitz', 6, 'pi_k', 0.50); ...
     'decoupled',   'decoup',  1,    struct('decouple', true)};
    fid = fopen(fullfile(out, 'conditions.csv'), 'w');
    fprintf(fid, 'name,factor,level\n');
    for i = 1:size(C,1), fprintf(fid, '%s,%s,%g\n', C{i,1}, C{i,2}, C{i,3}); end
    fclose(fid);
    for i = 1:size(C,1)
        fprintf('== %s\n', C{i,1});
        generate_dataset(201:240, 4, fullfile(out, C{i,1}), [], [], C{i,4});
    end
end
if any(strcmp(steps, 'doe'))
    out = fullfile(root, 'sim_calib_r1');  if ~exist(out, 'dir'), mkdir(out); end
    c1 = 0.0347*[0.5 0.75 1 1.5 2];  gm = [0.35 0.55 0.75];
    D = [];
    for a = c1, for g = gm, D(end+1,:) = [a g 0.0005]; end, end %#ok<AGROW>
    D = [D; 0.0347 0.55 0.00025; 0.0347 0.55 0.001];
    fid = fopen(fullfile(out, 'design.csv'), 'w');
    fprintf(fid, 'name,art1,gamma,art0\n');
    for i = 1:size(D,1), fprintf(fid, 'p%02d,%g,%g,%g\n', i, D(i,1), D(i,2), D(i,3)); end
    fclose(fid);
    for i = 1:size(D,1)
        fprintf('== tasarim noktasi %d/%d\n', i, size(D,1));
        generate_dataset(301:330, 4, fullfile(out, sprintf('p%02d', i)), [], struct('art1', D(i,1), 'gamma', D(i,2), 'art0', D(i,3)), OLD);
    end
end
if any(strcmp(steps, 'uncal'))
    generate_dataset(1:200, 12, fullfile(root, 'sim_uncal'), [], struct('art0', 0, 'art1', 0, 'motion', 1), OLD);
end
if any(strcmp(steps, 'v3'))
    generate_dataset(1:200, 12, fullfile(root, 'sim_v3'), [], [], struct('hrmod', true, 'oldp', true));
end
if any(strcmp(steps, 'half'))
    F = readtable(fullfile(root, 'sim_calib_r1', 'fit.csv'));
    for i = 1:height(F)
        generate_dataset(1:200, 12, fullfile(root, ['sim_' F.name{i}]), [], struct('art1', F.art1(i), 'gamma', F.gamma(i), 'art0', F.art0(i)), OLD);
    end
end
fprintf('run_revision_r1 bitti: %.0f s\n', toc(t0));
end
