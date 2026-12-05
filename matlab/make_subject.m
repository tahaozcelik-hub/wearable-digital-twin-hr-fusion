function subj = make_subject(id)
%MAKE_SUBJECT  Reproducible virtual subject: physiology, skin, strap and electrodes.

rs   = RandStream('mt19937ar', 'Seed', 1000 + id);
U    = @(a,b) a + (b-a)*rand(rs);
Nn   = @(m,s) m + s*randn(rs);
clip = @(x,a,b) min(max(x,a),b);

subj.id   = id;
subj.age  = round(U(20,65));
agef      = (subj.age - 20)/45;

% Heart and breathing
subj.hr_rest = clip(Nn(68,9), 48, 95);        % resting heart rate (bpm)
subj.hr_gain = U(0.8, 1.2);                   % gain of the response to exercise
subj.tau_on  = U(12, 25);                     % heart rate rise time constant (s)
subj.tau_off = U(25, 50);                     % heart rate recovery time constant (s)
subj.rr_rest = clip(Nn(15,2.5), 9, 22);       % respiratory rate (breaths/min)
subj.spo2    = clip(Nn(97.5,1.0), 94, 100);   % SpO2 (%)
subj.a_rsa   = U(0.03, 0.07)*(1 - 0.5*agef);  % depth of respiratory sinus arrhythmia
subj.a_lf    = U(0.02, 0.05);                 % depth of LF heart rate variability (0.04-0.15 Hz)
subj.a_vlf   = U(0.01, 0.03);                 % depth of VLF heart rate variability

% Skin
subj.fitz  = randi(rs, 6);                    % Fitzpatrick type I-VI
fm         = [0.02 0.04 0.08 0.14 0.25 0.38];
subj.f_mel = fm(subj.fitz) * U(0.85, 1.15);

% PPG
subj.pi_green = U(0.012, 0.040);              % perfusion index (AC/DC), green
subj.pi_ir    = U(0.005, 0.018);              % perfusion index, infrared
subj.pat      = clip(Nn(0.25,0.03), 0.17, 0.34); % pulse arrival time (s)
subj.a_riav   = U(0.04, 0.12);                % respiratory amplitude modulation
subj.a_riiv   = U(0.10, 0.40);                % respiratory baseline modulation (relative to PI)
subj.ppg.mu1  = U(1.00, 1.25);                % phase of the systolic peak at 60 bpm (rad)
subj.ppg.sg1  = U(0.42, 0.55);
subj.ppg.mu2  = subj.ppg.mu1 + U(1.6, 2.0);   % phase of the reflected wave
subj.ppg.sg2  = U(0.85, 1.15);
subj.ppg.A2   = clip(0.60 - 0.35*agef + Nn(0,0.05), 0.15, 0.70); % dicrotic amplitude, falls with age
subj.k_ven    = U(0.006, 0.020) * [1 0.5 0.6]; % venous motion artefact per wavelength (1/g)

% ECG (Gaussian phase model: P Q R S T)
subj.ecg.th      = deg2rad([-70 -15 0 15 100]);
subj.ecg.a       = [0.12 -0.10 1.00 -0.18 0.30] .* (1 + 0.15*randn(rs,1,5)); % mV
subj.ecg.b       = [0.25 0.10 0.10 0.10 0.40]  .* (1 + 0.08*randn(rs,1,5));
subj.ecg.gain    = U(0.6, 1.4);
subj.ecg.bw_resp = U(30e-6, 150e-6);          % respiratory baseline wander (V)
subj.ecg.k_acc   = U(50e-6, 250e-6);          % electrode motion artefact (V/g)

% Strap mechanics
subj.mech.fn    = U(5, 12);
subj.mech.zeta  = U(0.25, 0.60);
subj.mech.kc    = U(0.02, 0.08);
subj.mech.kleak = U(0.2, 0.8);

% Electrodes
subj.el.R    = 10^U(5.0, 5.7);
subj.el.dZ   = subj.el.R * U(0.05, 0.40);
subj.el.Voff = Nn(0, 5e-3);

% Motion signature
W = randn(rs, 3, 4);
subj.acc.W     = W ./ vecnorm(W);             % axis weights of each harmonic
subj.acc.ph    = 2*pi*rand(rs, 1, 4);
subj.acc.cad_k = clip(Nn(1,0.06), 0.85, 1.15); % cadence scale
subj.imu_bias  = 0.02*randn(rs, 1, 3);        % g

% Skin temperature
subj.tskin0    = U(31.5, 34.5);               % resting skin temperature (degC)
subj.tau_skin  = U(80, 200);                  % skin temperature time constant (s)
subj.temp_bias = clip(0.05*randn(rs), -0.1, 0.1);

% Electrodermal activity
subj.scl0       = 10^U(-0.3, 1.0);            % tonic conductance (uS)
subj.scr_rate   = U(1, 4);                    % SCR rate at rest (1/min)
subj.scr_tau    = U(2, 4);                    % SCR decay time constant (s)
subj.sweat_gain = U(0.5, 2.0);                % sweating gain during exercise
subj.el.Rc_eda  = 10^U(3.7, 4.7);             % EDA electrode contact resistance (ohm)
subj.eda_km     = U(0.2, 1.5);                % motion sensitivity of the contact resistance (1/g)

% Proneness to motion artefacts (strap fit, wrist anatomy)
subj.art_k = exp(0.35*randn(rs));
end
