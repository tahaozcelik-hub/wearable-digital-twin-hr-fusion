function S = gen_physiology(subj, scen, P, seed)
%GEN_PHYSIOLOGY  Physiological and environmental source signals seen by the sensors.
%
%   Output at the base rate 1/P.Ts:
%     S.pulse    Nx3  relative optical absorption modulation (green, red, infrared)
%     S.acc      Nx3  true wrist acceleration including gravity (g)
%     S.amb      Nx1  ambient light current at the photodiode (A)
%     S.ecg      Nx1  cardiac potential at the electrodes (V)
%     S.ecg_art  Nx1  baseline wander, electrode motion artefact and EMG (V)
%     S.eda      Nx1  skin conductance (S)
%     S.tskin    Nx1  skin temperature (degC)
%     S.tamb     Nx1  ambient temperature (degC)
%     S.dir, S.kc     time-varying direction and gain of the optical coupling
%     S.lab      reference values: heart rate, respiratory rate, SpO2, beat times, activity

rng(seed, 'twister');
Ts = P.Ts;  fs = 1/Ts;
A  = activity_table();

seg  = scen.seg;  K = numel(seg);
dur  = [seg.dur]; T = sum(dur); N = round(T*fs);
t    = (0:N-1)'*Ts;
edges = [0 cumsum(dur)];
sidx = ones(N,1);
for k = 1:K, sidx(t >= edges(k) & t < edges(k+1)) = k; end
acts = {seg.act};
pick = @(f) cellfun(@(a) A.(a).(f), acts);          % one value per segment
look = @(v) reshape(v(sidx), [], 1);                % segment values to samples

%% Heart rate trajectory
% Effort is drawn per segment as a fraction of the heart rate reserve (Karvonen), with
% HRmax = 208 - 0.7*age (Tanaka et al., 2001), so the same activity covers a wide heart rate range.
% Heart rate is further decoupled from the activity by effort before the record (recovery tail),
% arousal without effort, and a recovery with a fast and a slow component.
hr_max = 208 - 0.7*subj.age;
hrr    = hr_max - subj.hr_rest;
z_int  = randn(1,K);                                 % segment intensity shared by acceleration and effort
u_x    = 0.5*erfc(-(0.5*z_int + sqrt(0.75)*randn(1,K))/sqrt(2));   % uniform, correlation 0.5 with intensity
x_seg  = pick('xlo') + (pick('xhi') - pick('xlo')).*u_x;            % effort (fraction of the reserve)
x_seg  = min(0.97, subj.hr_gain*x_seg);
arous  = 0;
if rand < 0.20, arous = 5 + 15*rand; end             % heart rate rise without effort (bpm)
d_tgt  = look(x_seg*hrr + arous*(1 - x_seg));        % target above rest (bpm)
d0     = d_tgt(1);
if rand < 0.20, d0 = max(d0, (0.15 + 0.45*rand)*hrr); end   % record starts during recovery from earlier effort
fsl = 10;  tl = (0:1/fsl:T)';
d_t = interp1(t, d_tgt, tl, 'previous', 'extrap');
w_s = 0.2;  tau_slow = 3*subj.tau_off;               % slow recovery component
hf_ = zeros(size(tl));  hs_ = zeros(size(tl));
hf_(1) = (1 - w_s)*d0;  hs_(1) = w_s*d0;
for n = 2:numel(tl)
    tf = subj.tau_on;  ts = subj.tau_on;
    if (1 - w_s)*d_t(n) < hf_(n-1), tf = subj.tau_off; end
    if w_s*d_t(n) < hs_(n-1),       ts = tau_slow;     end
    hf_(n) = hf_(n-1) + ((1 - w_s)*d_t(n) - hf_(n-1))/(tf*fsl);
    hs_(n) = hs_(n-1) + (w_s*d_t(n) - hs_(n-1))/(ts*fsl);
end
hr = min(interp1(tl, subj.hr_rest + hf_ + hs_, t, 'linear', 'extrap'), 205);

%% Breathing (the rise scales with effort)
x_mid = (pick('xlo') + pick('xhi'))/2;
q_rr  = min(1.6, max(0.5, x_seg./max(x_mid, 1e-3)));
rr  = smooth1(look(subj.rr_rest + pick('dRR').*q_rr), fs, 12) .* (1 + 0.04*bnoise(t, [0.01 0.10], 4));
phr = 2*pi*(cumsum(rr/60)*Ts + rand);
r   = (sin(phr) + 0.15*sin(2*phr + 1)) / 1.1;

%% Heart rhythm: IPFM model with RSA, LF and VLF variability
lf   = bnoise(t, [0.04 0.15], 4);
vlf  = bnoise(t, [0.005 0.04], 2);
damp = min(1, (subj.hr_rest./hr).^2);               % variability falls during exercise
m    = 1 + damp.*(subj.a_rsa*r + subj.a_lf*lf + subj.a_vlf*vlf);
finst = hr/60 .* m;                                 % instantaneous beat frequency (Hz)
th   = 2*pi*(cumsum(finst)*Ts + rand);              % cardiac phase; R peak at th = 2*pi*k
kb   = (ceil(th(1)/(2*pi)) : floor(th(end)/(2*pi)))';
beat_t = interp1(th, t, 2*pi*kb);

%% Acceleration (gravity and an activity-specific dynamic part)
acc_dyn = zeros(N,3);  g_tgt = zeros(N,3);
ifac = exp(pick('isd').*z_int);                      % intensity of each segment
cfac = exp(0.08*randn(1,K));                         % cadence of each segment
benv = 1.6*max(0, bnoise(t, [0.05 0.5], 10));        % envelope of intermittent gestures
for k = 1:K
    a = A.(acts{k});
    inseg = double(sidx == k);
    e = smooth1(inseg, fs, 0.5);
    sig = zeros(N,3);
    if a.cad > 0
        cad = a.cad * cfac(k) * subj.acc.cad_k * (1 + 0.03*bnoise(t, [0.02 0.3], 4));
        psi = 2*pi*cumsum(cad/2)*Ts;                % arm swing at half the step rate
        for h = 1:4
            sig = sig + a.harm(h) * sin(h*psi + subj.acc.ph(h)) * subj.acc.W(:,h)';
        end
    end
    nb = a.noise * [bnoise(t, a.band, fs), bnoise(t, a.band, fs), bnoise(t, a.band, fs)];
    if a.burst, nb = nb .* benv; end
    acc_dyn = acc_dyn + (ifac(k)*e).*(sig + nb);
    g_tgt   = g_tgt + inseg .* (a.gdir/norm(a.gdir));
end
% Gestures change the orientation, so the projection of gravity drifts slowly.
bst   = smooth1(double(look(pick('burst'))), fs, 0.5);
rot   = smooth1(look(pick('rot').*ifac), fs, 1.0) .* (bst.*benv + (1 - bst));
g = smooth1(g_tgt, fs, 0.8) + 0.004*[bnoise(t,[0.02 0.3],4), bnoise(t,[0.02 0.3],4), bnoise(t,[0.02 0.3],4)] ...
    + rot.*[rednoise(t, 0.4, 0.05), rednoise(t, 0.4, 0.05), rednoise(t, 0.4, 0.05)];
g = g ./ vecnorm(g, 2, 2);
acc = g + acc_dyn;
a_mov = acc - smooth1(acc, fs, 2.0);                     % acceleration due to motion (posture removed)
env   = sqrt(smooth1(sum(a_mov.^2, 2), fs, 1.0));        % motion envelope (g rms)
coh_s = smooth1(look(pick('coh')), fs, 1.0);
inc_s = smooth1(look(pick('inc').*exp(0.30*randn(1,K))), fs, 1.0);

%% ECG: Gaussian phase model (McSharry, Sameni) with heart-rate-dependent scaling
hf  = sqrt(hr/60);  hf2 = sqrt(hf);
sc  = [hf2, hf, ones(N,1), hf, hf2];
thw = mod(th + pi, 2*pi) - pi;
z   = zeros(N,1);
for i = 1:5
    d = mod(thw - subj.ecg.th(i)*sc(:,i) + pi, 2*pi) - pi;
    z = z + subj.ecg.a(i) * exp(-d.^2 ./ (2*(subj.ecg.b(i)*hf).^2));
end
ecg = 1e-3 * subj.ecg.gain * z .* (1 + 0.08*r);     % V

ema_rms = smooth1(look(pick('ema')), fs, 1.0);
emg_rms = smooth1(look(pick('emg')), fs, 1.0);
w_e   = [0.5 0.5 0.7]/norm([0.5 0.5 0.7]);
bw    = subj.ecg.bw_resp*r + 50e-6*bnoise(t, [0.05 0.4], 4);
ema   = 0.7*ema_rms.*bnoise(t, [1 10], fs) + subj.ecg.k_acc*bpf(a_mov*w_e', fs, [0.5 8]);
emg   = emg_rms.*bnoise(t, [20 150], fs);
ecg_art = bw + ema + emg;

%% PPG: phase delayed by the pulse arrival time and a two-Gaussian pulse template
pat = subj.pat * (1 - 0.10*min(1, max(0, (hr - subj.hr_rest)/80)));
thp = interp1(t, th, t - pat, 'linear', 'extrap');
p   = pulse_template(mod(thp, 2*pi), sqrt(hr/60), subj.ppg);

% SpO2 per record: low saturation (82-94%) in a quarter of the records.
spo2 = subj.spo2;
if rand < P.cal.p_hypox, spo2 = 82 + 12*rand; end
Rr   = (110 - spo2)/25;                             % ratio of ratios (empirical calibration)
PI   = [subj.pi_green, Rr*subj.pi_ir, subj.pi_ir];
% Skin temperature follows ambient and activity; cold skin lowers the perfusion index.
AMBT  = struct('indoor', 23, 'outdoor', 12, 'dark', 23);            % ambient temperature (degC)
ta_s  = look(cellfun(@(s) AMBT.(s), {seg.amb}));
tsk_d = smooth1(subj.tskin0 + 0.12*(ta_s - 23) + look(pick('dT')), fs, subj.tau_skin);
vaso = (1 + 0.10*bnoise(t, [0.01 0.08], 2)) .* max(0.5, 1 + 0.08*(tsk_d - subj.tskin0));
amp  = (1 + subj.a_riav*r) .* vaso;
base = subj.a_riiv*r + 0.3*bnoise(t, [0.02 0.15], 4);
w_v  = [0.6 0.3 0.74]/norm([0.6 0.3 0.74]);
% Motion artefact, calibrated against PPG-DaLiA (P.cal):
%   art_coh  venous part, linearly related to acceleration (the optical coupling part is added in Simulink)
%   art_inc  part with an f^-2 spectrum that grows with the motion envelope by a power law and is not
%            linearly related to acceleration over long spans. A share rho^2 follows local motion through
%            a slowly varying zero-mean coupling to the low-pass acceleration; the rest is independent
%            of wrist acceleration (finger and tendon movement).
art_coh = P.cal.motion * (coh_s .* bpf(a_mov*w_v', fs, [0.5 5])) * subj.k_ven;
[b1, a1] = butter(1, 1.5/(fs/2));  [b2, a2] = butter(1, 0.3/(fs/2), 'high');
v     = filter(b2, a2, filter(b1, a1, a_mov));
v     = v ./ (sqrt(smooth1(sum(v.^2, 2), fs, 1.0)) + 1e-4);
wloc  = [bnoise(t,[0.03 0.3],4), bnoise(t,[0.03 0.3],4), bnoise(t,[0.03 0.3],4)];
u_loc = sum(wloc.*v, 2);
u_art = P.cal.rho*u_loc + sqrt(1 - P.cal.rho^2)*rednoise(t, 0.8, 0.3);
a_law = subj.art_k * P.cal.art1 * env.^P.cal.gamma .* env./(env + P.cal.a0);
art_inc = ((P.cal.art0 + inc_s.*a_law) .* u_art) * [1 0.6 0.7];
pulse = (amp.*p + base)*PI + art_coh + art_inc;

%% Ambient light: [photocurrent (A), flicker depth at twice the mains frequency]
AMB = struct('indoor', [0.3e-6 0.15], 'outdoor', [15e-6 0], 'dark', [5e-9 0]);
lv  = cellfun(@(s) AMB.(s)(1), {seg.amb});
fd  = cellfun(@(s) AMB.(s)(2), {seg.amb});
if isfield(P, 'ovr') && isfield(P.ovr, 'amb_level'), lv(:) = P.ovr.amb_level(1);  fd(:) = P.ovr.amb_level(2); end
amb = smooth1(look(lv), fs, 1.0) .* (1 + smooth1(look(fd), fs, 1.0).*sin(2*pi*2*P.env.f_mains*t + 2*pi*rand) ...
      + 0.15*bnoise(t, [0.02 0.5], 10));
amb = max(amb, 0);

%% Temperature sources
tamb  = smooth1(ta_s, fs, 5);
tskin = tsk_d + 0.03*bnoise(t, [0.005 0.05], 2);

%% Electrodermal activity: tonic level, sweating and phasic responses (Bateman kernel)
fse  = 20;  tg = (0:1/fse:T)';
rate = interp1(t, look(subj.scr_rate*pick('scr')), tg, 'previous', 'extrap')/60;   % events per second
ampl = (rand(size(tg)) < rate/fse) .* exp(log(0.15) + 0.7*randn(size(tg)));        % uS
tk   = (0:1/fse:30)';
kern = exp(-tk/subj.scr_tau) - exp(-tk/0.75);  kern = kern/max(kern);
ph   = conv(ampl, kern);  ph = ph(1:numel(tg));
sw   = smooth1(interp1(t, look(subj.sweat_gain*pick('sw')), tg, 'previous', 'extrap'), fse, 45);
scl  = subj.scl0*(1 + 0.05*bnoise(tg, [0.005 0.05], 2)) + sw;
eda  = 1e-6*interp1(tg, max(scl + ph, 0.05), t, 'linear', 'extrap');               % S

%% Output
S.t = t;  S.T = T;
S.pulse = pulse;  S.acc = acc;  S.amb = amb;  S.ecg = ecg;  S.ecg_art = ecg_art;
S.eda = eda;  S.tskin = tskin;  S.tamb = tamb;
dv = P.mech.dir/norm(P.mech.dir) + 0.5*[bnoise(t,[0.01 0.05],2), bnoise(t,[0.01 0.05],2), bnoise(t,[0.01 0.05],2)];
S.dir = dv ./ vecnorm(dv, 2, 2);
S.kc  = subj.mech.kc * P.cal.motion * coh_s .* (1 + 0.2*bnoise(t, [0.01 0.1], 2));
S.lab.hr      = hr;                % smooth heart rate trajectory (bpm)
S.lab.hr_inst = 60*finst;          % instantaneous heart rate (bpm)
S.lab.rr      = rr;                % respiratory rate (breaths/min)
S.lab.resp    = r;                 % respiratory waveform
S.lab.spo2    = spo2;
S.lab.beat_t  = beat_t;            % R peak times (s)
S.lab.act     = sidx;              % segment index
S.lab.edges   = edges;
end


function A = activity_table()
% Columns:
%   xlo, xhi   effort range (fraction of the heart rate reserve)
%   dRR        rise of the respiratory rate at mid effort (breaths/min)
%   cad, harm  step or pedal rate (Hz) and harmonic amplitudes of the periodic part (g)
%   noise, band  broadband acceleration (g rms per axis) and its band (Hz)
%   burst      intermittent gestures
%   rot        orientation change by gestures (unit vector deviation, rms per axis)
%   emg, ema   ECG muscle and electrode motion artefact (V rms)
%   gdir       mean direction of gravity
%   scr, sw    SCR rate factor and tonic conductance rise by sweating (uS)
%   dT         skin temperature change (degC)
%   coh, inc   factors of the PPG artefact parts linearly related / not related to acceleration
%   isd        log-scale spread of the segment intensity
% Acceleration levels follow the activity medians of PPG-DaLiA (running is not in PPG-DaLiA and is extrapolated).
f = {'xlo','xhi','dRR','cad','harm','noise','band','burst','rot','emg','ema','gdir','scr','sw','dT','coh','inc','isd'};
T = { ...
 'rest',   0.00, 0.03,  0, 0,    [0 0 0 0],             0.005, [0.5 12], false, 0.004,  4e-6,   8e-6, [0.10 0.15 0.98], 1.0, 0.0,  0.0, 1.0, 1.0, 0.30; ...
 'walk',  0.15, 0.45,  6, 1.80, [0.27 0.40 0.11 0.13], 0.060, [0.5 12], false, 0.040, 15e-6,  60e-6, [0.90 0.20 0.35], 2.0, 0.5, -0.3, 1.0, 1.0, 0.25; ...
 'run',   0.50, 0.92, 16, 2.75, [0.50 1.10 0.30 0.40], 0.150, [0.5 15], false, 0.040, 40e-6, 250e-6, [0.55 0.25 0.80], 4.0, 3.0, -0.8, 1.0, 1.0, 0.20; ...
 'hand',   0.02, 0.25,  1, 0,    [0 0 0 0],             0.070, [0.5 5],  true,  0.180, 25e-6,  40e-6, [0.35 0.60 0.72], 1.5, 0.2,  0.0, 0.5, 1.1, 0.60; ...
 'stairs',0.35, 0.80,  9, 1.60, [0.25 0.42 0.15 0.15], 0.100, [0.5 12], false, 0.040, 20e-6,  90e-6, [0.85 0.25 0.45], 2.5, 1.0, -0.3, 1.3, 1.3, 0.25; ...
 'cycle', 0.25, 0.80, 10, 1.40, [0.06 0.18 0.03 0.06], 0.280, [1 15],   false, 0.060, 20e-6,  60e-6, [0.30 0.10 0.95], 3.0, 2.0, -0.6, 0.8, 0.5, 0.30; ...
 'drive',  0.02, 0.15,  1, 0,    [0 0 0 0],             0.120, [1 12],   false, 0.120,  8e-6,  20e-6, [0.50 0.30 0.80], 1.2, 0.0,  0.0, 0.6, 0.6, 0.35; ...
 'desk',   0.00, 0.08,  0, 0,    [0 0 0 0],             0.012, [0.5 8],  true,  0.030,  6e-6,  12e-6, [0.20 0.35 0.92], 1.2, 0.0,  0.0, 0.5, 1.0, 0.80};
for i = 1:size(T,1)
    A.(T{i,1}) = cell2struct(T(i,2:end)', f', 1);
end
end


function u = rednoise(t, fc, fhp)
% Unit-rms red noise: power falls as f^-2 above fc and is suppressed below fhp.
fsg = 50;  fs = 1/(t(2) - t(1));  n = numel(t);  pad = 4000;
w = randn(ceil(n/fs*fsg) + 2 + pad, 1);
[b1, a1] = butter(1, fc/(fsg/2));
[b2, a2] = butter(1, fhp/(fsg/2), 'high');
y = filter(b2, a2, filter(b1, a1, w));
y = y(pad+1:end);  y = y/std(y);
u = interp1((0:numel(y)-1)'/fsg, y, t, 'pchip');
end


function p = pulse_template(u, s, pp)
% u: pulse phase in [0, 2*pi). s: sqrt(HR/60); systole shortens less than the RR interval.
p = zeros(size(u));
mu1 = pp.mu1*s;  sg1 = pp.sg1*s;  mu2 = pp.mu2*s;  sg2 = pp.sg2*s;
for w = -1:1
    uu = u + 2*pi*w;
    p = p + exp(-(uu - mu1).^2 ./ (2*sg1.^2)) + pp.A2*exp(-(uu - mu2).^2 ./ (2*sg2.^2));
end
end


function y = smooth1(x, fs, tau)
a = exp(-1/(tau*fs));
y = filter(1-a, [1 -a], x, a*x(1,:));
end


function x = bnoise(t, band, fsg)
% Unit-rms band-limited Gaussian noise, generated at the rate fsg and interpolated to t.
fs  = 1/(t(2) - t(1));  n = numel(t);
pad = 4000;
ng  = ceil(n/fs*fsg) + 2 + pad;
[z, p, k] = butter(2, band/(fsg/2), 'bandpass');
y = sosfilt(zp2sos(z, p, k), randn(ng,1));
y = y(pad+1:end);  y = y/std(y);
if abs(fsg - fs) < 1e-9
    x = y(1:n);
else
    x = interp1((0:numel(y)-1)'/fsg, y, t, 'pchip');
end
end


function y = bpf(x, fs, band)
[z, p, k] = butter(2, band/(fs/2), 'bandpass');
y = sosfilt(zp2sos(z, p, k), x);
end
