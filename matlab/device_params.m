function P = device_params()
%DEVICE_PARAMS  Nominal component-level parameters of the wrist device.
%
%   [DS]   value taken from the component data sheet
%   [DS*]  value attributed to the data sheet but not confirmed from the document
%   [VAR]  design choice or assumption (sampled per subject or swept in the robustness study)
%
%   Data sheets: MAX86140/MAX86141 (optical AFE), SFH 7072 (LEDs and photodiode),
%   MAX30003 (ECG AFE), ICM-42688-P (IMU), AD5940/AD5941 (EDA AFE), TMP117 (temperature).
%
%   The published training set was generated with earlier values of five parameters:
%   ppg.in_afe 25 pA, ppg.idark 1 nA, ppg.alc_eps 1e-3, ecg.en 130 nV/rtHz, ecg.Vdc_max 0.3 V.
%   generate_dataset restores them with the legacy_ppg and legacy_ecg options.
%
%   The SFH 7072 green LED is rated for 25 mA continuous and 300 mA pulsed (10 us pulses).
%   Operation at up to 124 mA with 117.3 us pulses should be checked against the current data sheet.

P.Ts = 1e-3;                          % base simulation step (s)

% Environment
P.env.f_mains  = 50.0;                % mains frequency (Hz)
P.env.T_skin_K = 305;                 % skin temperature (K)

% Skin optics
P.skin.f_mel    = 0.04;               % [VAR] melanin volume fraction of the epidermis
P.skin.L_epi_cm = 0.012;              % [VAR] effective two-way path length in the epidermis (cm)

% Optical front end: SFH 7072 (LEDs, photodiode) and MAX86141 (AFE)
P.ppg.fs         = 100;               % [DS] sampling rate (sps)
P.ppg.lambda     = [526 660 950];     % [DS] green / red / infrared peak wavelength (nm)
P.ppg.CTR0       = [4e-5 1.2e-4 1.0e-4]; % [VAR] current transfer ratio on melanin-free skin (A_PD / A_LED)
P.ppg.agc        = true;              % set the LED current from the DC photocurrent target
P.ppg.Idc_target = 1.0e-6;            % [VAR] DC photocurrent target (A)
P.ppg.Iled       = [20e-3 10e-3 10e-3]; % LED currents when agc is false (A)
P.ppg.Iled_max   = 124e-3;            % [DS] largest LED current of the driver (A)
P.ppg.Iled_bits  = 8;                 % [DS] LED current DAC resolution
P.ppg.t_int      = 117.3e-6;          % [DS] integration time (s)
P.ppg.FS         = 4e-6;              % [DS] ADC full-scale photocurrent (A)
P.ppg.nbits      = 19;                % [DS] ADC resolution
P.ppg.in_afe     = 56e-12;            % [DS] input-referred noise at t_int = 117.3 us (A rms per sample)
P.ppg.idark      = 0.4e-9;            % [DS] photodiode dark current, typical (A)
P.ppg.alc_eps    = 3.2e-4;            % [DS] residual of ambient light cancellation (ratio, > 70 dB)
P.ppg.alc_dt     = 150e-6;            % [VAR] time between the ambient and the LED sample (s)

% Strap and sensor mechanics (mass-spring-damper)
P.mech.fn    = 8;                     % [VAR] natural frequency (Hz)
P.mech.zeta  = 0.35;                  % [VAR] damping ratio
P.mech.kc    = 0.04;                  % [VAR] optical coupling modulation (1/g)
P.mech.kleak = 0.5;                   % [VAR] ambient light leakage modulation (1/g)
P.mech.dir   = [0.20 0.30 0.93];      % sensor normal (normalised in derive_params)

% ECG front end: MAX30003 with dry electrodes
P.ecg.fs      = 250;                  % [DS] sampling rate (sps)
P.ecg.gain    = 20;                   % [DS] channel gain (V/V)
P.ecg.Vref    = 1.0;                  % [DS] ADC reference (V)
P.ecg.nbits   = 18;                   % [DS] ADC resolution (signed)
P.ecg.f_hp    = 0.5;                  % [DS] high-pass corner (Hz)
P.ecg.f_lp    = 40;                   % [DS] low-pass corner (Hz)
P.ecg.CMRR_dB = 115;                  % [DS] common-mode rejection (dB)
P.ecg.Zin     = 500e6;                % [DS] input impedance (ohm)
P.ecg.en      = 67e-9;                % [DS] input-referred noise density (V/rtHz): 0.82 uVrms in 150 Hz
P.ecg.Vdc_max = 0.65;                 % [DS] tolerated electrode DC offset (V) at 1.8 V supply
P.ecg.R_el    = 200e3;                % [VAR] electrode-skin resistance near 50 Hz (ohm)
P.ecg.dZ      = 50e3;                 % [VAR] impedance mismatch between the two electrodes (ohm)
P.ecg.Voff    = 5e-3;                 % [VAR] half-cell offset difference (V)
P.ecg.Vcm_pl  = 50e-3;                % [VAR] common-mode mains voltage on the body (V peak)

% Accelerometer: ICM-42688-P
P.imu.fs      = 50;                   % [DS*] output data rate (Hz)
P.imu.range_g = 8;                    % [DS] range (+-g)
P.imu.nbits   = 16;                   % [DS] resolution
P.imu.nd      = 70e-6;                % [DS] noise density (g/rtHz)
P.imu.f_aaf   = 20;                   % [DS*] internal low-pass bandwidth (Hz)
P.imu.bias    = [0 0 0];              % [VAR] zero-g offset (g)

% EDA front end: AD5941 with dry wrist electrodes
P.eda.fs    = 4;                      % [VAR] output rate (Hz)
P.eda.Vexc  = 0.5;                    % [VAR] excitation voltage (V)
P.eda.Gmax  = 100e-6;                 % [VAR] upper end of the measurement range (S)
P.eda.nbits = 16;                     % [DS] ADC resolution
P.eda.in    = 1e-12;                  % [DS*] input-referred current noise (A/rtHz)
P.eda.f_lp  = 1.5;                    % [VAR] low-pass bandwidth (Hz)
P.eda.Rc    = 20e3;                   % [VAR] electrode contact resistance (ohm)
P.eda.km    = 0.5;                    % [VAR] motion sensitivity of the contact resistance (1/g)

% Skin temperature: TMP117 with a thermal RC model
P.temp.fs      = 4;                   % [VAR] output rate (Hz)
P.temp.lsb     = 0.0078125;           % [DS] resolution (degC per LSB)
P.temp.noise   = 0.004;               % [DS] measurement noise (degC rms)
P.temp.bias    = 0;                   % [DS] device offset, within +-0.1 degC (set per subject)
P.temp.w_skin  = 0.90;                % [VAR] skin-to-sensor / sensor-to-ambient thermal divider
P.temp.tau     = 15;                  % [VAR] sensor thermal time constant (s)
P.temp.dT_self = 0.02;                % [VAR] self-heating (degC)

% Motion artefact calibration against PPG-DaLiA (python/calib_compare.py)
P.cal.motion  = 0.55;                 % scale of the artefact that is linearly related to acceleration
P.cal.art0    = 0.0005;               % artefact floor at rest (rms, relative to DC)
P.cal.art1    = 0.0347;               % coefficient of the artefact not linearly related to acceleration (rms)
P.cal.gamma   = 0.55;                 % exponent of the artefact amplitude versus the motion envelope
P.cal.a0      = 0.03;                 % knee of the power law at low intensity (g)
P.cal.p_hypox = 0.25;                 % probability of a low-SpO2 record
P.cal.rho     = 0.80;                 % share of the artefact amplitude that follows local motion

% Noise seeds (replaced per record by apply_subject)
P.seed.ppg_shot = [11 12 13];
P.seed.ppg_afe  = [21 22 23];
P.seed.ecg      = 31;
P.seed.imu      = [41 42 43];
P.seed.eda      = 51;
P.seed.temp     = 61;
end
