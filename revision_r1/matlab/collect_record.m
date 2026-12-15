function rec = collect_record(out, P, S, subj, scen)
%COLLECT_RECORD  Benzetim ciktisini ve referans etiketleri tek bir kayit yapisinda toplar.

rec.ppg = int32(squeeze(out.ppg_counts.Data));     % Nx3 ADC sayimi (yesil, kirmizi, IR)
rec.ecg = int32(squeeze(out.ecg_counts.Data));     % Nx1 ADC sayimi
rec.acc = int16(squeeze(out.acc_counts.Data));     % Nx3 ADC sayimi
if size(rec.ppg,2) ~= 3, rec.ppg = rec.ppg.'; end
if size(rec.acc,2) ~= 3, rec.acc = rec.acc.'; end
rec.ecg  = rec.ecg(:);
rec.eda  = int32(squeeze(out.eda_counts.Data));    % Nx1 ADC sayimi
rec.temp = int16(squeeze(out.temp_counts.Data));   % Nx1 ADC sayimi (LSB = P.temp.lsb degC)
rec.eda  = rec.eda(:);  rec.temp = rec.temp(:);
rec.fs   = struct('ppg', P.ppg.fs, 'ecg', P.ecg.fs, 'acc', P.imu.fs, 'eda', P.eda.fs, 'temp', P.temp.fs);
rec.ref.eda_uS = 1e6*S.eda(1:250:end);             % 4 Hz gercek deri iletkenligi
rec.ref.tskin  = S.tskin(1:250:end);               % 4 Hz gercek deri sicakligi

fsl = 10;  dec = round(1/(P.Ts*fsl));
rec.lab.fs      = fsl;
rec.lab.t       = S.t(1:dec:end);
rec.lab.hr      = S.lab.hr_inst(1:dec:end);        % anlik HR (bpm)
rec.lab.hr_s    = S.lab.hr(1:dec:end);             % duzgun HR yorungesi (bpm)
rec.lab.rr      = S.lab.rr(1:dec:end);             % solunum hizi (soluk/dk)
code = struct('rest', 0, 'walk', 1, 'run', 2, 'hand', 3, 'stairs', 4, 'cycle', 5, 'drive', 6, 'desk', 7);
segc = cellfun(@(a) code.(a), {scen.seg.act});
rec.lab.act     = reshape(segc(S.lab.act(1:dec:end)), [], 1);   % 0 dinlenme, 1 yuruyus, 2 kosu, 3 el, 4 merdiven, 5 bisiklet, 6 araba, 7 masa basi
rec.lab.seg     = S.lab.act(1:dec:end);                         % senaryo parca indeksi
rec.lab.spo2    = S.lab.spo2;
rec.lab.beat_t  = S.lab.beat_t;
rec.lab.edges   = S.lab.edges;

rec.subj = subj;  rec.scen = scen;  rec.P = P;
end
