function rec = collect_record(out, P, S, subj, scen)
%COLLECT_RECORD  Gather the simulation output and the reference labels in one record.
%
%   ppg  Nx3 int32  ADC counts (green, red, infrared)     acc   Nx3 int16  ADC counts
%   ecg  Nx1 int32  ADC counts                            eda   Nx1 int32  ADC counts
%   temp Nx1 int16  ADC counts (one count is P.temp.lsb degC)
%   lab  labels at 10 Hz; activity codes: 0 rest, 1 walk, 2 run, 3 hand, 4 stairs, 5 cycle, 6 drive, 7 desk

rec.ppg = int32(squeeze(out.ppg_counts.Data));
rec.ecg = int32(squeeze(out.ecg_counts.Data));
rec.acc = int16(squeeze(out.acc_counts.Data));
if size(rec.ppg,2) ~= 3, rec.ppg = rec.ppg.'; end
if size(rec.acc,2) ~= 3, rec.acc = rec.acc.'; end
rec.ecg  = rec.ecg(:);
rec.eda  = int32(squeeze(out.eda_counts.Data));
rec.temp = int16(squeeze(out.temp_counts.Data));
rec.eda  = rec.eda(:);  rec.temp = rec.temp(:);
rec.fs   = struct('ppg', P.ppg.fs, 'ecg', P.ecg.fs, 'acc', P.imu.fs, 'eda', P.eda.fs, 'temp', P.temp.fs);
rec.ref.eda_uS = 1e6*S.eda(1:250:end);             % true skin conductance at 4 Hz
rec.ref.tskin  = S.tskin(1:250:end);               % true skin temperature at 4 Hz

fsl = 10;  dec = round(1/(P.Ts*fsl));
rec.lab.fs      = fsl;
rec.lab.t       = S.t(1:dec:end);
rec.lab.hr      = S.lab.hr_inst(1:dec:end);        % instantaneous heart rate (bpm)
rec.lab.hr_s    = S.lab.hr(1:dec:end);             % smooth heart rate trajectory (bpm)
rec.lab.rr      = S.lab.rr(1:dec:end);             % respiratory rate (breaths/min)
code = struct('rest', 0, 'walk', 1, 'run', 2, 'hand', 3, 'stairs', 4, 'cycle', 5, 'drive', 6, 'desk', 7);
segc = cellfun(@(a) code.(a), {scen.seg.act});
rec.lab.act     = reshape(segc(S.lab.act(1:dec:end)), [], 1);
rec.lab.seg     = S.lab.act(1:dec:end);            % index of the scenario segment
rec.lab.spo2    = S.lab.spo2;
rec.lab.beat_t  = S.lab.beat_t;
rec.lab.edges   = S.lab.edges;

rec.subj = subj;  rec.scen = scen;  rec.P = P;
end
