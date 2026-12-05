function run_training_set(outdir)
%RUN_TRAINING_SET  Generate the training dataset: 200 virtual subjects x 12 records (133.4 h).
%   Uses the front-end values of the published dataset (legacy_ppg and legacy_ecg, see device_params).
%   Output: data/sim_train

if nargin < 1 || isempty(outdir)
    outdir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'data', 'sim_train');
end
generate_dataset(1:200, 12, outdir, [], [], struct('legacy_ppg', true, 'legacy_ecg', true));
end
