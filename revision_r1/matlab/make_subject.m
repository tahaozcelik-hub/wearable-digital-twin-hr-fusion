function subj = make_subject(id)
%MAKE_SUBJECT  Tekrarlanabilir sanal denek (fizyoloji + deri + kayis + elektrot).

rs   = RandStream('mt19937ar', 'Seed', 1000 + id);
U    = @(a,b) a + (b-a)*rand(rs);
Nn   = @(m,s) m + s*randn(rs);
clip = @(x,a,b) min(max(x,a),b);

subj.id   = id;
subj.age  = round(U(20,65));
agef      = (subj.age - 20)/45;

% Kardiyo-solunum
subj.hr_rest = clip(Nn(68,9), 48, 95);        % dinlenim kalp hizi (bpm)
subj.hr_gain = U(0.8, 1.2);                   % egzersiz yanit kazanci
subj.tau_on  = U(12, 25);                     % HR yukselme zaman sabiti (s)
subj.tau_off = U(25, 50);                     % HR toparlanma zaman sabiti (s)
subj.rr_rest = clip(Nn(15,2.5), 9, 22);       % solunum hizi (soluk/dk)
subj.spo2    = clip(Nn(97.5,1.0), 94, 100);   % SpO2 (%)
subj.a_rsa   = U(0.03, 0.07)*(1 - 0.5*agef);  % solunumsal sinus aritmisi derinligi
subj.a_lf    = U(0.02, 0.05);                 % LF (0.04-0.15 Hz) HRV derinligi
subj.a_vlf   = U(0.01, 0.03);                 % VLF HRV derinligi

% Deri
subj.fitz  = randi(rs, 6);                    % Fitzpatrick I-VI
fm         = [0.02 0.04 0.08 0.14 0.25 0.38];
subj.f_mel = fm(subj.fitz) * U(0.85, 1.15);

% PPG
subj.pi_green = U(0.012, 0.040);              % perfuzyon indeksi (AC/DC), yesil
subj.pi_ir    = U(0.005, 0.018);              % perfuzyon indeksi, IR
subj.pat      = clip(Nn(0.25,0.03), 0.17, 0.34); % nabiz varis suresi (s)
subj.a_riav   = U(0.04, 0.12);                % solunumsal genlik modulasyonu
subj.a_riiv   = U(0.10, 0.40);                % solunumsal taban modulasyonu (PI'ye oranla)
subj.ppg.mu1  = U(1.00, 1.25);                % sistolik tepe fazi (rad, 60 bpm'de)
subj.ppg.sg1  = U(0.42, 0.55);
subj.ppg.mu2  = subj.ppg.mu1 + U(1.6, 2.0);   % yansiyan dalga fazi
subj.ppg.sg2  = U(0.85, 1.15);
subj.ppg.A2   = clip(0.60 - 0.35*agef + Nn(0,0.05), 0.15, 0.70); % yasla azalan dikrotik genlik
subj.k_ven    = U(0.006, 0.020) * [1 0.5 0.6]; % venoz hareket artefakti (1/g), dalga boyuna gore

% EKG (faz-uzayi Gauss modeli: P Q R S T)
subj.ecg.th      = deg2rad([-70 -15 0 15 100]);
subj.ecg.a       = [0.12 -0.10 1.00 -0.18 0.30] .* (1 + 0.15*randn(rs,1,5)); % mV
subj.ecg.b       = [0.25 0.10 0.10 0.10 0.40]  .* (1 + 0.08*randn(rs,1,5));
subj.ecg.gain    = U(0.6, 1.4);
subj.ecg.bw_resp = U(30e-6, 150e-6);          % solunumsal taban kaymasi (V)
subj.ecg.k_acc   = U(50e-6, 250e-6);          % ivmeyle iliskili elektrot artefakti (V/g)

% Kayis mekanigi
subj.mech.fn    = U(5, 12);
subj.mech.zeta  = U(0.25, 0.60);
subj.mech.kc    = U(0.02, 0.08);
subj.mech.kleak = U(0.2, 0.8);

% Elektrotlar
subj.el.R    = 10^U(5.0, 5.7);
subj.el.dZ   = subj.el.R * U(0.05, 0.40);
subj.el.Voff = Nn(0, 5e-3);

% Hareket imzasi
W = randn(rs, 3, 4);
subj.acc.W     = W ./ vecnorm(W);             % harmonik basina eksen dagilimi
subj.acc.ph    = 2*pi*rand(rs, 1, 4);
subj.acc.cad_k = clip(Nn(1,0.06), 0.85, 1.15); % kadans olcegi
subj.imu_bias  = 0.02*randn(rs, 1, 3);        % g

% Deri sicakligi
subj.tskin0    = U(31.5, 34.5);               % dinlenim deri sicakligi (degC)
subj.tau_skin  = U(80, 200);                  % deri sicakligi zaman sabiti (s)
subj.temp_bias = clip(0.05*randn(rs), -0.1, 0.1);

% Elektrodermal aktivite
subj.scl0       = 10^U(-0.3, 1.0);            % tonik iletkenlik (uS)
subj.scr_rate   = U(1, 4);                    % dinlenimde SCR sikligi (1/dk)
subj.scr_tau    = U(2, 4);                    % SCR sonum zaman sabiti (s)
subj.sweat_gain = U(0.5, 2.0);                % egzersizde terleme kazanci
subj.el.Rc_eda  = 10^U(3.7, 4.7);             % EDA elektrot temas direnci (ohm)
subj.eda_km     = U(0.2, 1.5);                % temas direncinin harekete duyarliligi (1/g)

% Hareket artefaktina yatkinlik (kayis oturusu, bilek anatomisi): DaLiA'daki denekler arasi SNR yayilimina gore
subj.art_k = exp(0.35*randn(rs));
end
