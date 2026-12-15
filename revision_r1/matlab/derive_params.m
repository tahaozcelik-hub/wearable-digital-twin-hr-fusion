function P = derive_params(P)
%DERIVE_PARAMS  Nominal parametrelerden Simulink bloklarinin kullandigi turetilmis
%   buyuklukleri (P.d.*) hesaplar. Parametre degistirildikten sonra tekrar cagrilmalidir.

q   = 1.602176634e-19;
kB  = 1.380649e-23;
fsb = 1/P.Ts;

% ---- PPG optik zinciri ---------------------------------------------------
% Melanin sogurmasi (Jacques): mu_a = 6.6e11 * lambda^-3.33  [1/cm], lambda nm
mu_mel       = 6.6e11 * P.ppg.lambda.^(-3.33);
att          = exp(-mu_mel * P.skin.f_mel * P.skin.L_epi_cm);
P.d.ppg_CTR  = P.ppg.CTR0 .* att;

if P.ppg.agc
    lsb  = P.ppg.Iled_max / (2^P.ppg.Iled_bits - 1);
    Iled = P.ppg.Idc_target ./ P.d.ppg_CTR;
    Iled = min(P.ppg.Iled_max, max(lsb, round(Iled/lsb)*lsb));
else
    Iled = P.ppg.Iled;
end
P.d.ppg_Iled    = Iled;
P.d.ppg_IledCTR = Iled .* P.d.ppg_CTR;              % DC fotoakim (A)
P.d.ppg_Ts      = 1/P.ppg.fs;
P.d.ppg_B       = 1/(2*P.ppg.t_int);                % entegrasyonun gurultu bant genisligi (Hz)
P.d.ppg_2qB     = 2*q*P.d.ppg_B;
P.d.ppg_lsb_inv = 2^P.ppg.nbits / P.ppg.FS;         % sayim / A
P.d.ppg_max     = 2^P.ppg.nbits - 1;
P.d.alc_k       = P.ppg.alc_dt / P.Ts;
P.d.ppg_Iled_avg = Iled * P.ppg.t_int * P.ppg.fs;   % ortalama LED akimi (A) -- guc analizi icin

% ---- Kayis mekanigi: H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2) -------------
wn = 2*pi*P.mech.fn;
[P.d.mech_num, P.d.mech_den] = bilinear(wn^2, [1 2*P.mech.zeta*wn wn^2], fsb);
P.mech.dir = P.mech.dir / norm(P.mech.dir);

% ---- EKG zinciri ---------------------------------------------------------
[P.d.ecg_hp_num, P.d.ecg_hp_den] = butter(1, P.ecg.f_hp/(fsb/2), 'high');
[P.d.ecg_lp_num, P.d.ecg_lp_den] = butter(2, P.ecg.f_lp/(fsb/2));
en_el            = sqrt(4*kB*P.env.T_skin_K*2*P.ecg.R_el);      % elektrot isil gurultusu
P.d.ecg_vn       = sqrt(P.ecg.en^2 + en_el^2) * sqrt(fsb/2);    % V rms / taban ornegi
P.d.ecg_cm2diff  = P.ecg.dZ/P.ecg.Zin + 10^(-P.ecg.CMRR_dB/20); % ortak mod -> fark donusumu
P.d.ecg_Ts       = 1/P.ecg.fs;
P.d.ecg_lsb_inv  = 2^(P.ecg.nbits-1) / P.ecg.Vref;              % sayim / V (kazanc sonrasi)
P.d.ecg_max      = 2^(P.ecg.nbits-1) - 1;

% ---- IMU zinciri ---------------------------------------------------------
[P.d.imu_num, P.d.imu_den] = butter(2, P.imu.f_aaf/(fsb/2));
P.d.imu_n        = P.imu.nd * sqrt(fsb/2);                      % g rms / taban ornegi
P.d.imu_Ts       = 1/P.imu.fs;
P.d.imu_lsb_inv  = 2^(P.imu.nbits-1) / P.imu.range_g;           % sayim / g
P.d.imu_max      = 2^(P.imu.nbits-1) - 1;

% ---- EDA zinciri ---------------------------------------------------------
[P.d.eda_num, P.d.eda_den] = butter(2, P.eda.f_lp/(fsb/2));
P.d.eda_in       = P.eda.in * sqrt(fsb/2);                      % A rms / taban ornegi
P.d.eda_Ts       = 1/P.eda.fs;
P.d.eda_lsb_inv  = 2^P.eda.nbits / (P.eda.Vexc*P.eda.Gmax);     % sayim / A
P.d.eda_max      = 2^P.eda.nbits - 1;

% ---- Sicaklik zinciri (birinci derece isil RC) ---------------------------
a = exp(-P.Ts/P.temp.tau);
P.d.temp_num = [1-a 0];
P.d.temp_den = [1 -a];
P.d.temp_Ts  = 1/P.temp.fs;
if ~isfield(P.d, 'temp_T0'), P.d.temp_T0 = 33; end              % baslangic sensor sicakligi (make_siminput ayarlar)
end
