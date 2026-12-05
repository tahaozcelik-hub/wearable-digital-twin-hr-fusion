function report_trial(rec)
%REPORT_TRIAL  Sanity check of a trial record against its reference values.
%   Prints the optical operating point and, per segment, the heart rate from the reference,
%   the ECG R peaks and the PPG spectrum, next to the dominant frequency of the acceleration.

P = rec.P;  fs = rec.fs;  lab = rec.lab;  seg = rec.scen.seg;  K = numel(seg);
edges = lab.edges;

ecg = double(rec.ecg) / P.d.ecg_lsb_inv / P.ecg.gain * 1e3;     % mV, input-referred
ppg = double(rec.ppg);                                          % counts
acc = double(rec.acc) / P.d.imu_lsb_inv;                        % g
te = (0:numel(ecg)-1)'/fs.ecg;  tp = (0:size(ppg,1)-1)'/fs.ppg;  ta = (0:size(acc,1)-1)'/fs.acc;

[b, a]   = butter(2, [0.5 4]/(fs.ppg/2));   ppg_ac = filtfilt(b, a, ppg);
[be, ae] = butter(2, [5 30]/(fs.ecg/2));    ecg_f  = filtfilt(be, ae, ecg);
[ba, aa] = butter(2, [0.5 10]/(fs.acc/2));  acc_ac = filtfilt(ba, aa, acc);

s = rec.subj;
fprintf('\nSubject: age %d | Fitzpatrick %d (melanin %.3f) | resting HR %.1f | RR %.1f | SpO2 %.1f | green PI %.2f%%\n', ...
    s.age, s.fitz, s.f_mel, s.hr_rest, s.rr_rest, s.spo2, 100*s.pi_green);
fprintf('\nOptical operating point (green / red / infrared)\n');
fprintf('LED current (mA)       : %6.1f %6.1f %6.1f\n', 1e3*P.d.ppg_Iled);
fprintf('DC photocurrent (uA)   : %6.3f %6.3f %6.3f\n', 1e6*P.d.ppg_IledCTR);
fprintf('Measured DC / full scale: %6.3f %6.3f %6.3f\n', mean(ppg)/P.d.ppg_max);
fprintf('ADC saturation ratio   : %6.4f %6.4f %6.4f\n', mean(ppg >= P.d.ppg_max | ppg <= 0));

fprintf('\nHeart rate per segment (bpm)\n');
fprintf('%-7s %-8s %9s %8s %9s %9s\n', 'segment', 'ambient', 'reference', 'ECG', 'PPG FFT', 'ACC peak');
for k = 1:K
    t0 = edges(k) + 8;  t1 = edges(k+1);
    hr_ref = mean(lab.hr(lab.t >= t0 & lab.t < t1));

    x  = ecg_f(te >= t0 & te < t1);
    xs = sort(x);
    [~, loc] = findpeaks(x, 'MinPeakHeight', 0.5*xs(round(0.995*numel(xs))), 'MinPeakDistance', round(0.27*fs.ecg));
    hr_e = 60*fs.ecg/median(diff(loc));

    hr_p = 60*specpeak(ppg_ac(tp >= t0 & tp < t1, 1), fs.ppg, [0.7 3.5]);
    am   = vecnorm(acc_ac(ta >= t0 & ta < t1, :), 2, 2);
    f_a  = 60*specpeak(am - mean(am), fs.acc, [0.7 3.5]);
    fprintf('%-7s %-8s %9.1f %8.1f %9.1f %9.1f\n', seg(k).act, seg(k).amb, hr_ref, hr_e, hr_p, f_a);
end

i0  = tp >= 8 & tp < edges(2);
acr = std(ppg_ac(i0,2))/mean(ppg(i0,2));  aci = std(ppg_ac(i0,3))/mean(ppg(i0,3));
fprintf('\nRatio of ratios at rest R = %.3f -> SpO2 estimate %.1f%% (reference %.1f%%)\n', ...
    acr/aci, 110 - 25*acr/aci, lab.spo2);

eda = double(rec.eda) / P.d.eda_lsb_inv / P.eda.Vexc * 1e6;     % uS
tmp = double(rec.temp) * P.temp.lsb;                            % degC
fprintf('EDA : measured mean %.2f uS, true mean %.2f uS (contact resistance %.1f kohm)\n', ...
    mean(eda), mean(rec.ref.eda_uS), P.eda.Rc/1e3);
fprintf('Temp: measured %.2f -> %.2f degC, true skin %.2f -> %.2f degC\n', ...
    tmp(1), tmp(end), rec.ref.tskin(1), rec.ref.tskin(end));
end


function fpk = specpeak(x, fs, band)
x = x(:) - mean(x);
nfft = 2^15;
X = abs(fft(x .* hann(numel(x)), nfft));
f = (0:nfft-1)'*fs/nfft;
i = f >= band(1) & f <= band(2);
fi = f(i);  [~, im] = max(X(i));
fpk = fi(im);
end
