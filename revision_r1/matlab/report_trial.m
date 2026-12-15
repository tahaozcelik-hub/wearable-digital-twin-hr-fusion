function report_trial(rec, figdir)
%REPORT_TRIAL  Deneme kaydinin akil saglamasi: referansla karsilastirma + tani sekli.

if ~exist(figdir, 'dir'), mkdir(figdir); end
P = rec.P;  fs = rec.fs;  lab = rec.lab;  seg = rec.scen.seg;  K = numel(seg);
edges = lab.edges;

ecg = double(rec.ecg) / P.d.ecg_lsb_inv / P.ecg.gain * 1e3;     % mV, giris-referansli
ppg = double(rec.ppg);                                          % sayim
acc = double(rec.acc) / P.d.imu_lsb_inv;                        % g
te = (0:numel(ecg)-1)'/fs.ecg;  tp = (0:size(ppg,1)-1)'/fs.ppg;  ta = (0:size(acc,1)-1)'/fs.acc;

[b, a]   = butter(2, [0.5 4]/(fs.ppg/2));   ppg_ac = filtfilt(b, a, ppg);
[be, ae] = butter(2, [5 30]/(fs.ecg/2));    ecg_f  = filtfilt(be, ae, ecg);
[ba, aa] = butter(2, [0.5 10]/(fs.acc/2));  acc_ac = filtfilt(ba, aa, acc);

fprintf('\n--- Denek ---\n');
s = rec.subj;
fprintf('yas %d | Fitzpatrick %d (melanin %.3f) | dinlenim HR %.1f | RR %.1f | SpO2 %.1f | PI yesil %.2f%%\n', ...
    s.age, s.fitz, s.f_mel, s.hr_rest, s.rr_rest, s.spo2, 100*s.pi_green);
fprintf('\n--- Optik calisma noktasi (yesil / kirmizi / IR) ---\n');
fprintf('LED akimi (mA)      : %6.1f %6.1f %6.1f\n', 1e3*P.d.ppg_Iled);
fprintf('DC fotoakim (uA)    : %6.3f %6.3f %6.3f\n', 1e6*P.d.ppg_IledCTR);
fprintf('Olculen DC / tam olc: %6.3f %6.3f %6.3f\n', mean(ppg)/P.d.ppg_max);
fprintf('ADC doyma orani     : %6.4f %6.4f %6.4f\n', mean(ppg >= P.d.ppg_max | ppg <= 0));

fprintf('\n--- Parca bazinda kalp hizi (bpm) ---\n');
fprintf('%-6s %-8s %8s %8s %10s %12s\n', 'parca', 'ortam', 'referans', 'EKG-R', 'PPG-FFT', 'ivme tepe');
for k = 1:K
    t0 = edges(k) + 8;  t1 = edges(k+1);
    hr_ref = mean(lab.hr(lab.t >= t0 & lab.t < t1));

    x = ecg_f(te >= t0 & te < t1);
    [~, loc] = findpeaks(x, 'MinPeakHeight', 0.5*prctile(x, 99.5), 'MinPeakDistance', round(0.27*fs.ecg));
    hr_e = 60*fs.ecg/median(diff(loc));

    hr_p = 60*specpeak(ppg_ac(tp >= t0 & tp < t1, 1), fs.ppg, [0.7 3.5]);
    am   = vecnorm(acc_ac(ta >= t0 & ta < t1, :), 2, 2);
    f_a  = 60*specpeak(am - mean(am), fs.acc, [0.7 3.5]);
    fprintf('%-6s %-8s %8.1f %8.1f %10.1f %12.1f\n', seg(k).act, seg(k).amb, hr_ref, hr_e, hr_p, f_a);
end

i0 = tp >= 8 & tp < edges(2);
acr = std(ppg_ac(i0,2))/mean(ppg(i0,2));  aci = std(ppg_ac(i0,3))/mean(ppg(i0,3));
fprintf('\nDinlenimde oranlarin orani R = %.3f -> SpO2 kestirimi %.1f%% (referans %.1f%%)\n', ...
    acr/aci, 110 - 25*acr/aci, lab.spo2);

% ---- Tani sekli ----------------------------------------------------------
eda = double(rec.eda) / P.d.eda_lsb_inv / P.eda.Vexc * 1e6;      % uS
tmp = double(rec.temp) * P.temp.lsb;                            % degC
tq  = (0:numel(eda)-1)'/fs.eda;  tr = (0:numel(rec.ref.eda_uS)-1)'/4;
fprintf('EDA  : olculen ort. %.2f uS, gercek ort. %.2f uS (temas direnci %.1f kohm)\n', ...
    mean(eda), mean(rec.ref.eda_uS), P.eda.Rc/1e3);
fprintf('Sicak: olculen %.2f -> %.2f degC, gercek deri %.2f -> %.2f degC\n', ...
    tmp(1), tmp(end), rec.ref.tskin(1), rec.ref.tskin(end));

fig = figure('Visible', 'off', 'Position', [50 50 1500 1250], 'Color', 'w');
tl = tiledlayout(fig, 5, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
shade = @(ax) arrayfun(@(k) xline(ax, edges(k), ':', seg(k).act, 'LabelVerticalAlignment', 'bottom'), 1:K);

ax = nexttile(tl);  plot(ax, te, ecg, 'Color', [0.1 0.1 0.1]);  shade(ax);
title(ax, 'EKG (giris-referansli)');  ylabel(ax, 'mV');  xlim(ax, [0 edges(end)]);  ylim(ax, [-1.5 2.5]);

zr = [20 26];
ax = nexttile(tl);  plot(ax, te, ecg, 'k');  xlim(ax, zr);  title(ax, 'Dinlenim: EKG yakin plan');  ylabel(ax, 'mV');

ax = nexttile(tl);  plot(ax, tp, ppg_ac(:,1), 'Color', [0 0.5 0.2]);  shade(ax);
title(ax, 'PPG yesil, 0.5-4 Hz');  ylabel(ax, 'ADC sayimi');  xlim(ax, [0 edges(end)]);

ax = nexttile(tl);  hold(ax, 'on');
cols = [0 0.5 0.2; 0.8 0.1 0.1; 0.4 0.2 0.6];  nm = {'yesil', 'kirmizi', 'IR'};
for c = 1:3
    i = tp >= zr(1) & tp < zr(2);
    plot(ax, tp(i), -ppg_ac(i,c)/std(ppg_ac(i,c)) - 3*(c-1), 'Color', cols(c,:), 'DisplayName', nm{c});
end
xlim(ax, zr);  title(ax, 'Dinlenim: PPG yakin plan (ters cevrilmis, normalize)');  legend(ax, 'Location', 'eastoutside');

ax = nexttile(tl);  plot(ax, ta, acc);  shade(ax);
title(ax, 'Ivmeolcer');  ylabel(ax, 'g');  xlim(ax, [0 edges(end)]);  legend(ax, {'x','y','z'}, 'Location', 'eastoutside');

zq = edges(3) + [25 31];
ie = te >= zq(1) & te < zq(2);  ip = tp >= zq(1) & tp < zq(2);
ax = nexttile(tl);  hold(ax, 'on');
plot(ax, te(ie), ecg(ie)/std(ecg(ie)), 'k', 'DisplayName', 'EKG');
plot(ax, tp(ip), -ppg_ac(ip,1)/std(ppg_ac(ip,1)) - 6, 'Color', cols(1,:), 'DisplayName', 'PPG yesil');
xlim(ax, zq);  title(ax, 'Kosu: EKG ve PPG yakin plan (normalize)');  legend(ax, 'Location', 'eastoutside');

ax = nexttile(tl);  plot(ax, lab.t, lab.hr, 'Color', [0.8 0.1 0.1]);  hold(ax, 'on');
plot(ax, lab.t, lab.rr, 'Color', [0.1 0.3 0.8]);  shade(ax);
title(ax, 'Referans: kalp hizi ve solunum hizi');  ylabel(ax, '1/dk');  xlabel(ax, 's');
xlim(ax, [0 edges(end)]);  legend(ax, {'HR', 'RR'}, 'Location', 'eastoutside');

ax = nexttile(tl);
[sg, f, tt] = spectrogram(ppg_ac(:,1), hann(8*fs.ppg), 7*fs.ppg, 4096, fs.ppg);
sg = abs(sg);  sg = sg ./ max(sg, [], 1);
imagesc(ax, tt, 60*f, sg);  axis(ax, 'xy');  ylim(ax, [30 220]);  hold(ax, 'on');
plot(ax, lab.t, lab.hr_s, 'w-', 'LineWidth', 1.2);
title(ax, 'PPG yesil spektrogrami (beyaz: referans HR)');  ylabel(ax, '1/dk');  xlabel(ax, 's');

ax = nexttile(tl);  plot(ax, tr, rec.ref.eda_uS, 'Color', [0.6 0.6 0.6], 'LineWidth', 2);  hold(ax, 'on');
plot(ax, tq, eda, 'Color', [0.1 0.4 0.7]);  shade(ax);
title(ax, 'EDA');  ylabel(ax, '\muS');  xlabel(ax, 's');  xlim(ax, [0 edges(end)]);
legend(ax, {'gercek', 'olculen'}, 'Location', 'eastoutside');

ax = nexttile(tl);  plot(ax, tr, rec.ref.tskin, 'Color', [0.6 0.6 0.6], 'LineWidth', 2);  hold(ax, 'on');
plot(ax, (0:numel(tmp)-1)'/fs.temp, tmp, 'Color', [0.8 0.4 0.1]);
title(ax, 'Deri sicakligi');  ylabel(ax, '\circC');  xlabel(ax, 's');  xlim(ax, [0 edges(end)]);
legend(ax, {'gercek deri', 'sensor'}, 'Location', 'eastoutside');

f_out = fullfile(figdir, 'trial_subj001.png');
exportgraphics(fig, f_out, 'Resolution', 110);
close(fig);
fprintf('\nSekil: %s\n', f_out);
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
