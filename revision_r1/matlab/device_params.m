function P = device_params()
%DEVICE_PARAMS  Giyilebilir cihazin bilesen-duzeyi nominal parametreleri.
%
%   [DS]  : veri sayfasi degeri (5 Aralik 2026'da asagidaki kaynaklarla karsilastirildi)
%   [DS?] : veri sayfasindan geldigi dusunulen ama belgenin kendisinden DOGRULANAMAYAN deger
%   [VAR] : tasarim/varsayim parametresi (denek bazinda orneklenir ya da Deney 6'da taranir)
%
%   Cikis hizlari, sim-to-real testte kullanilacak acik veri setleriyle
%   (PPG-DaLiA / WESAD bilek: BVP 64 Hz, ACC 32 Hz; BIDMC: 125 Hz) yeniden
%   ornekleme ile eslestirilecek sekilde secildi.
%
%   Kaynaklar: MAX86140/MAX86141 veri sayfasi (Analog Devices); SFH 7072 veri sayfasi (ams-OSRAM; okunan surum
%   taslak alfa.3, 2016 -- guncel surum 1.6 ile tekrar bakilmali); MAX30003 veri sayfasi Rev 1; ICM-42688-P urun
%   sayfasi (DS-000347 v1.9); TMP117 SNOSD82D; AD5940/AD5941 veri sayfasi.
%   Dogrulamada degisen degerler: ppg.in_afe 25 -> 56 pA, ppg.idark 1 -> 0.4 nA, ppg.alc_eps 1e-3 -> 3.2e-4,
%   ecg.en 130 -> 67 nV/rtHz, ecg.Vdc_max 0.3 -> 0.65 V. Egitim verisi (data/sim_v2) eski degerlerle uretilmistir;
%   etkisi dayaniklilik taramasindaki 'oldparams' kosuluyla olculur.
%   Acik nokta: SFH 7072 yesil LED'in surekli akim siniri 25 mA, darbe siniri 300 mA (tp = 10 us); 117.3 us'lik
%   darbede 124 mA'e (MAX86141 surucu siniri) izin verilip verilmedigi guncel veri sayfasindan teyit edilmeli.

P.Ts = 1e-3;                          % taban benzetim adimi (s) -> 1 kHz

% ---- Ortam ---------------------------------------------------------------
P.env.f_mains  = 50.0;                % sebeke frekansi (Hz)
P.env.T_skin_K = 305;                 % deri sicakligi (K)

% ---- Deri optigi ---------------------------------------------------------
P.skin.f_mel    = 0.04;               % [VAR] epidermis melanin hacim orani (Fitzpatrick'e bagli)
P.skin.L_epi_cm = 0.012;              % [VAR] epidermiste etkin cift-gecis yol uzunlugu (cm)

% ---- Optik on-uc: OSRAM SFH 7072 (LED+PD) + MAX86141 (AFE) ---------------
P.ppg.fs         = 100;               % [DS] ornekleme hizi (sps)
P.ppg.lambda     = [526 660 950];     % [DS] yesil / kirmizi / IR tepe dalga boyu (nm)
P.ppg.CTR0       = [4e-5 1.2e-4 1.0e-4]; % [VAR] melaninsiz deride akim aktarim orani (A_PD / A_LED)
P.ppg.agc        = true;              % LED akimini DC hedefine gore ayarla (bellenim AGC'si)
P.ppg.Idc_target = 1.0e-6;            % [VAR] AGC DC fotoakim hedefi (A)
P.ppg.Iled       = [20e-3 10e-3 10e-3]; % agc=false iken LED akimlari (A)
P.ppg.Iled_max   = 124e-3;            % [DS] en buyuk LED akimi (A): MAX86141 surucu araligi (LED darbe siniri icin basliga bkz.)
P.ppg.Iled_bits  = 8;                 % [DS] LED akim DAC cozunurlugu
P.ppg.t_int      = 117.3e-6;          % [DS] entegrasyon suresi (s)
P.ppg.FS         = 4e-6;              % [DS] ADC tam olcek fotoakim (A)
P.ppg.nbits      = 19;                % [DS] ADC cozunurlugu
P.ppg.in_afe     = 56e-12;            % [DS] karanlik akim giris-referansli gurultu, t_int = 117.3 us (A rms / ornek)
P.ppg.idark      = 0.4e-9;            % [DS] fotodiyot karanlik akimi (A): tipik 0.4 nA, en cok 2 nA (VR = 5 V)
P.ppg.alc_eps    = 3.2e-4;            % [DS] ortam isigi bastirma artigi (oran): > 70 dB (120 Hz)
P.ppg.alc_dt     = 150e-6;            % [VAR] ortam ve LED ornekleri arasi sure (s)

% ---- Kayis-sensor mekanigi (kutle-yay-sonum) -----------------------------
P.mech.fn    = 8;                     % [VAR] dogal frekans (Hz) -- kayis sikiligi
P.mech.zeta  = 0.35;                  % [VAR] sonum orani
P.mech.kc    = 0.04;                  % [VAR] optik kuplaj modulasyonu (1/g)
P.mech.kleak = 0.5;                   % [VAR] ortam isigi sizinti modulasyonu (1/g)
P.mech.dir   = [0.20 0.30 0.93];      % sensor normaline izdusum (birim vektore indirgenir)

% ---- EKG on-uc: MAX30003 + kuru elektrotlar ------------------------------
P.ecg.fs      = 250;                  % [DS] ornekleme hizi (sps)
P.ecg.gain    = 20;                   % [DS] kanal kazanci (V/V)
P.ecg.Vref    = 1.0;                  % [DS] ADC referansi (V)
P.ecg.nbits   = 18;                   % [DS] ADC cozunurlugu (isaretli)
P.ecg.f_hp    = 0.5;                  % [DS] yuksek geciren kose (Hz)
P.ecg.f_lp    = 40;                   % [DS] alcak geciren kose (Hz)
P.ecg.CMRR_dB = 115;                  % [DS] ortak mod bastirma (dB)
P.ecg.Zin     = 500e6;                % [DS] giris empedansi (ohm): > 500 Mohm (urun sayfasi; veri sayfasi tipik 1500 Mohm)
P.ecg.en      = 67e-9;                % [DS] giris-referansli gurultu yogunlugu (V/rtHz): 0.82 uVrms / sqrt(150 Hz), kazanc 20
P.ecg.Vdc_max = 0.65;                 % [DS] tolere edilen elektrot DC ofseti (V): +-650 mV (1.8 V besleme; 1.1 V'ta +-300 mV)
P.ecg.R_el    = 200e3;                % [VAR] elektrot-deri direnci (ohm, 50 Hz civari)
P.ecg.dZ      = 50e3;                 % [VAR] iki elektrot arasi empedans uyumsuzlugu (ohm)
P.ecg.Voff    = 5e-3;                 % [VAR] yari-hucre ofset farki (V)
P.ecg.Vcm_pl  = 50e-3;                % [VAR] govdedeki ortak mod sebeke gerilimi (V tepe)

% ---- IMU: ICM-42688-P (ivmeolcer) ----------------------------------------
P.imu.fs      = 50;                   % [DS?] cikis veri hizi (Hz)
P.imu.range_g = 8;                    % [DS] olcum araligi (+-g)
P.imu.nbits   = 16;                   % [DS] cozunurluk
P.imu.nd      = 70e-6;                % [DS] gurultu yogunlugu (g/rtHz)
P.imu.f_aaf   = 20;                   % [DS?] dahili alcak geciren bant genisligi (Hz)
P.imu.bias    = [0 0 0];              % [VAR] sifir-g ofseti (g)

% ---- EDA on-uc: AD5941 + kuru bilek elektrotlari -------------------------
P.eda.fs    = 4;                      % [VAR] cikis hizi (Hz) -- Empatica E4 ile ayni
P.eda.Vexc  = 0.5;                    % [VAR] uyarim gerilimi (V)
P.eda.Gmax  = 100e-6;                 % [VAR] olcum araligi ust siniri (S)
P.eda.nbits = 16;                     % [DS] ADC cozunurlugu
P.eda.in    = 1e-12;                  % [DS?] giris-referansli akim gurultusu (A/rtHz)
P.eda.f_lp  = 1.5;                    % [VAR] ortalama/alcak geciren bant genisligi (Hz)
P.eda.Rc    = 20e3;                   % [VAR] elektrot temas direnci (ohm)
P.eda.km    = 0.5;                    % [VAR] temas direncinin harekete duyarliligi (1/g)

% ---- Deri sicakligi: TMP117 + isil RC modeli -----------------------------
P.temp.fs      = 4;                   % [VAR] cikis hizi (Hz)
P.temp.lsb     = 0.0078125;           % [DS] cozunurluk (degC / LSB)
P.temp.noise   = 0.004;               % [DS] olcum gurultusu (degC rms): ortalamasiz std ~1 LSB (0.0078), 8 ortalamayla ~0.003
P.temp.bias    = 0;                   % [DS] cihaz ofseti, +-0.1 degC icinde (denek bazinda)
P.temp.w_skin  = 0.90;                % [VAR] deri-sensor / sensor-ortam isil direnc bolucusu
P.temp.tau     = 15;                  % [VAR] sensor isil zaman sabiti (s)
P.temp.dT_self = 0.02;                % [VAR] kendi kendine isinma (degC)

% ---- Hareket artefakti kalibrasyonu (PPG-DaLiA'ya gore, bkz. python/scripts/calib_compare.py)
P.cal.motion = 0.55;                  % ivmeyle dogrusal iliskili artefaktin olcegi (kuplaj + venoz)
P.cal.art0   = 0.0005;                % hareketsiz durumdaki artefakt tabani (DC'ye oranla, rms)
P.cal.art1   = 0.0347;                % ivmeyle dogrusal iliskisiz artefakt katsayisi (rms)
P.cal.gamma  = 0.55;                  % artefakt genliginin hareket zarfina gore ussu
P.cal.a0     = 0.03;                  % us yasasinin dusuk siddetteki kirilma noktasi (g)
P.cal.p_hypox = 0.25;                % dusuk SpO2li kayit olasiligi (SpO2 gorevi icin aralik genisletme)
P.cal.rho    = 0.80;                  % iliskisiz artefaktin yerel olarak harekete bagli genlik payi

% ---- Rastgele tohumlar (kayit bazinda degistirilir) ----------------------
P.seed.ppg_shot = [11 12 13];
P.seed.ppg_afe  = [21 22 23];
P.seed.ecg      = 31;
P.seed.imu      = [41 42 43];
P.seed.eda      = 51;
P.seed.temp     = 61;
end
