function build_wearable_twin()
%BUILD_WEARABLE_TWIN  Giyilebilir cihazin davranissal Simulink modelini programatik kurar.
%
%   Alt sistemler:
%     Strap_Mechanics      ivmenin zamanla degisen kuplaj yonune izdusumu -> kutle-yay-sonum -> optik kuplaj ve isik sizintisi
%     PPG_AFE_MAX86141     LED * doku * kuplaj + ortam isigi; ALC artigi; shot + elektronik gurultu; 19-bit ADC
%     ECG_AFE_MAX30003     elektrot uyumsuzlugu ile sebeke girisimi; gurultu; HPF; kazanc; LPF; 18-bit ADC
%     IMU_ICM42688P        bias + gurultu; kenar yumusatma; 16-bit ADC
%     EDA_AFE_AD5941       sabit gerilim uyarimi; harekete duyarli seri temas direnci; LPF; 16-bit ADC
%     TEMP_TMP117          deri/ortam isil bolucusu; sensor isil RC'si; ofset + gurultu; 7.8 mK cozunurluk
%
%   Tum parametreler calisma alanindaki P yapisindan okunur (device_params + derive_params).

mdl  = 'wearable_twin';
here = fileparts(mfilename('fullpath'));
slx  = fullfile(here, [mdl '.slx']);
if bdIsLoaded(mdl), close_system(mdl, 0); end
if exist(slx, 'file'), delete(slx); end

load_system('simulink');
new_system(mdl);
set_param(mdl, 'SolverType','Fixed-step', 'Solver','FixedStepDiscrete', 'FixedStep','P.Ts', ...
    'EnableMultiTasking','off', 'StopTime','10', 'ReturnWorkspaceOutputs','on', ...
    'SaveTime','off', 'SaveOutput','off', 'SaveState','off', 'SaveFinalState','off', 'SignalLogging','off');

nblk = 0;
    function blk(lib, name, varargin)
        col = mod(nblk, 8);  row = floor(nblk/8);  nblk = nblk + 1;
        pos = [40 + 130*col, 40 + 80*row, 110 + 130*col, 80 + 80*row];
        add_block(['simulink/' lib], [mdl '/' name], 'Position', pos, varargin{:});
    end

FW  = {'SampleTime','P.Ts', 'Interpolate','off', 'OutputAfterFinalValue','Holding final value'};
DTF = 'Discrete/Discrete Transfer Fcn';

% ---- Kaynaklar (gen_physiology ciktilari) --------------------------------
blk('Sources/From Workspace', 'srcPulse', 'VariableName','src_pulse',   FW{:});
blk('Sources/From Workspace', 'srcAcc',   'VariableName','src_acc',     FW{:});
blk('Sources/From Workspace', 'srcAmb',   'VariableName','src_amb',     FW{:});
blk('Sources/From Workspace', 'srcEcg',   'VariableName','src_ecg',     FW{:});
blk('Sources/From Workspace', 'srcArt',   'VariableName','src_ecg_art', FW{:});

% ---- Kayis mekanigi ------------------------------------------------------
blk('Sources/From Workspace', 'srcDir', 'VariableName','src_dir', FW{:});
blk('Sources/From Workspace', 'srcKc',  'VariableName','src_kc',  FW{:});
blk('Math Operations/Dot Product', 'MECH_dir');
blk(DTF,                    'MECH_res', 'Numerator','P.d.mech_num', 'Denominator','P.d.mech_den', 'SampleTime','P.Ts');
blk('Math Operations/Product', 'MECH_kc', 'Inputs','2');
blk('Math Operations/Bias', 'MECH_c',   'Bias','1');
blk('Math Operations/Gain', 'MECH_kl',  'Gain','P.mech.kleak');
blk('Math Operations/Bias', 'MECH_lb',  'Bias','1');
blk('Discontinuities/Saturation', 'MECH_lsat', 'UpperLimit','inf', 'LowerLimit','0');

% ---- PPG optik on-uc -----------------------------------------------------
blk('Math Operations/Gain',    'PPG_neg',      'Gain','-1');
blk('Math Operations/Bias',    'PPG_one',      'Bias','1');
blk('Math Operations/Product', 'PPG_cpl',      'Inputs','2');
blk('Math Operations/Gain',    'PPG_led',      'Gain','P.d.ppg_IledCTR');
blk('Math Operations/Product', 'PPG_ambleak',  'Inputs','2');
blk('Math Operations/Gain',    'PPG_alc_eps',  'Gain','P.ppg.alc_eps');
blk(DTF,                       'PPG_alc_diff', 'Numerator','P.d.alc_k*[1 -1]', 'Denominator','[1 0]', 'SampleTime','P.Ts');
blk('Math Operations/Add',     'PPG_sum_meas', 'Inputs','+++');
blk('Math Operations/Gain',    'PPG_amb2',     'Gain','2');
blk('Sources/Constant',        'PPG_idark',    'Value','2*P.ppg.idark', 'SampleTime','P.Ts');
blk('Math Operations/Add',     'PPG_sum_shot', 'Inputs','+++');
blk('Discrete/Zero-Order Hold','PPG_zoh_meas', 'SampleTime','P.d.ppg_Ts');
blk('Discrete/Zero-Order Hold','PPG_zoh_shot', 'SampleTime','P.d.ppg_Ts');
blk('Math Operations/Gain',    'PPG_shotgain', 'Gain','P.d.ppg_2qB');
blk('Math Operations/Sqrt',    'PPG_sqrt');
blk('Sources/Random Number',   'PPG_rn_shot',  'Mean','0', 'Variance','1', 'Seed','P.seed.ppg_shot', 'SampleTime','P.d.ppg_Ts');
blk('Math Operations/Product', 'PPG_shotprod', 'Inputs','2');
blk('Sources/Random Number',   'PPG_rn_afe',   'Mean','0', 'Variance','P.ppg.in_afe^2', 'Seed','P.seed.ppg_afe', 'SampleTime','P.d.ppg_Ts');
blk('Math Operations/Add',     'PPG_sum_n',    'Inputs','+++');
blk('Math Operations/Gain',    'PPG_adc',      'Gain','P.d.ppg_lsb_inv');
blk('Math Operations/Rounding Function', 'PPG_round', 'Operator','round');
blk('Discontinuities/Saturation', 'PPG_sat',   'UpperLimit','P.d.ppg_max', 'LowerLimit','0');

% ---- EKG on-uc -----------------------------------------------------------
blk('Sources/Sine Wave',       'ECG_pl',     'SineType','Time based', 'Amplitude','P.ecg.Vcm_pl', ...
                                             'Frequency','2*pi*P.env.f_mains', 'SampleTime','P.Ts');
blk('Math Operations/Gain',    'ECG_plgain', 'Gain','P.d.ecg_cm2diff');
blk('Sources/Random Number',   'ECG_rn',     'Mean','0', 'Variance','P.d.ecg_vn^2', 'Seed','P.seed.ecg', 'SampleTime','P.Ts');
blk('Sources/Constant',        'ECG_off',    'Value','P.ecg.Voff', 'SampleTime','P.Ts');
blk('Math Operations/Add',     'ECG_sum',    'Inputs','+++++');
blk('Discontinuities/Saturation', 'ECG_insat', 'UpperLimit','P.ecg.Vdc_max', 'LowerLimit','-P.ecg.Vdc_max');
blk(DTF,                       'ECG_hp',     'Numerator','P.d.ecg_hp_num', 'Denominator','P.d.ecg_hp_den', 'SampleTime','P.Ts');
blk('Math Operations/Gain',    'ECG_gain',   'Gain','P.ecg.gain');
blk(DTF,                       'ECG_lp',     'Numerator','P.d.ecg_lp_num', 'Denominator','P.d.ecg_lp_den', 'SampleTime','P.Ts');
blk('Discrete/Zero-Order Hold','ECG_zoh',    'SampleTime','P.d.ecg_Ts');
blk('Math Operations/Gain',    'ECG_adc',    'Gain','P.d.ecg_lsb_inv');
blk('Math Operations/Rounding Function', 'ECG_round', 'Operator','round');
blk('Discontinuities/Saturation', 'ECG_sat', 'UpperLimit','P.d.ecg_max', 'LowerLimit','-P.d.ecg_max');

% ---- IMU -----------------------------------------------------------------
blk('Sources/Constant',        'IMU_bias',  'Value','P.imu.bias', 'SampleTime','P.Ts');
blk('Sources/Random Number',   'IMU_rn',    'Mean','0', 'Variance','P.d.imu_n^2', 'Seed','P.seed.imu', 'SampleTime','P.Ts');
blk('Math Operations/Add',     'IMU_sum',   'Inputs','+++');
blk(DTF,                       'IMU_aaf',   'Numerator','P.d.imu_num', 'Denominator','P.d.imu_den', 'SampleTime','P.Ts');
blk('Discrete/Zero-Order Hold','IMU_zoh',   'SampleTime','P.d.imu_Ts');
blk('Math Operations/Gain',    'IMU_adc',   'Gain','P.d.imu_lsb_inv');
blk('Math Operations/Rounding Function', 'IMU_round', 'Operator','round');
blk('Discontinuities/Saturation', 'IMU_sat', 'UpperLimit','P.d.imu_max', 'LowerLimit','-P.d.imu_max');

% ---- EDA on-uc: sabit gerilim uyarimi, seri temas direnci ---------------
blk('Sources/From Workspace',  'srcEda',     'VariableName','src_eda', FW{:});
blk('Math Operations/Math Function', 'EDA_recipG', 'Operator','reciprocal');
blk('Math Operations/Abs',     'EDA_abs');
blk('Math Operations/Gain',    'EDA_km',     'Gain','P.eda.km');
blk('Math Operations/Bias',    'EDA_one',    'Bias','1');
blk('Math Operations/Gain',    'EDA_rc',     'Gain','P.eda.Rc');
blk('Math Operations/Add',     'EDA_rsum',   'Inputs','++');
blk('Math Operations/Math Function', 'EDA_recipR', 'Operator','reciprocal');
blk('Math Operations/Gain',    'EDA_vexc',   'Gain','P.eda.Vexc');
blk('Sources/Random Number',   'EDA_rn',     'Mean','0', 'Variance','P.d.eda_in^2', 'Seed','P.seed.eda', 'SampleTime','P.Ts');
blk('Math Operations/Add',     'EDA_isum',   'Inputs','++');
blk(DTF,                       'EDA_lp',     'Numerator','P.d.eda_num', 'Denominator','P.d.eda_den', 'SampleTime','P.Ts');
blk('Discrete/Zero-Order Hold','EDA_zoh',    'SampleTime','P.d.eda_Ts');
blk('Math Operations/Gain',    'EDA_adc',    'Gain','P.d.eda_lsb_inv');
blk('Math Operations/Rounding Function', 'EDA_round', 'Operator','round');
blk('Discontinuities/Saturation', 'EDA_sat', 'UpperLimit','P.d.eda_max', 'LowerLimit','0');

% ---- Sicaklik: deri/ortam isil bolucusu + sensor isil RC'si --------------
blk('Sources/From Workspace',  'srcTskin',  'VariableName','src_tskin', FW{:});
blk('Sources/From Workspace',  'srcTamb',   'VariableName','src_tamb',  FW{:});
blk('Math Operations/Gain',    'TMP_wsk',   'Gain','P.temp.w_skin');
blk('Math Operations/Gain',    'TMP_wam',   'Gain','1-P.temp.w_skin');
blk('Sources/Constant',        'TMP_c0',    'Value','P.temp.dT_self + P.temp.bias - P.d.temp_T0', 'SampleTime','P.Ts');
blk('Math Operations/Add',     'TMP_sum',   'Inputs','+++');
blk(DTF,                       'TMP_rc',    'Numerator','P.d.temp_num', 'Denominator','P.d.temp_den', 'SampleTime','P.Ts');
blk('Math Operations/Bias',    'TMP_T0',    'Bias','P.d.temp_T0');
blk('Discrete/Zero-Order Hold','TMP_zoh',   'SampleTime','P.d.temp_Ts');
blk('Sources/Random Number',   'TMP_rn',    'Mean','0', 'Variance','P.temp.noise^2', 'Seed','P.seed.temp', 'SampleTime','P.d.temp_Ts');
blk('Math Operations/Add',     'TMP_nsum',  'Inputs','++');
blk('Math Operations/Gain',    'TMP_adc',   'Gain','1/P.temp.lsb');
blk('Math Operations/Rounding Function', 'TMP_round', 'Operator','round');
blk('Discontinuities/Saturation', 'TMP_sat', 'UpperLimit','32767', 'LowerLimit','-32768');

% ---- Cikislar ------------------------------------------------------------
TW = {'SaveFormat','Timeseries', 'SampleTime','-1', 'MaxDataPoints','inf'};
blk('Sinks/To Workspace', 'out_eda',  'VariableName','eda_counts',  TW{:});
blk('Sinks/To Workspace', 'out_temp', 'VariableName','temp_counts', TW{:});
blk('Sinks/To Workspace', 'out_ppg', 'VariableName','ppg_counts', TW{:});
blk('Sinks/To Workspace', 'out_ecg', 'VariableName','ecg_counts', TW{:});
blk('Sinks/To Workspace', 'out_acc', 'VariableName','acc_counts', TW{:});

% ---- Baglantilar ---------------------------------------------------------
C = { ...
 'srcAcc/1','MECH_dir/1';        'srcDir/1','MECH_dir/2';       'MECH_dir/1','MECH_res/1'; ...
 'MECH_res/1','MECH_kc/1';       'srcKc/1','MECH_kc/2';         'MECH_kc/1','MECH_c/1'; ...
 'MECH_res/1','MECH_kl/1';       'MECH_kl/1','MECH_lb/1';       'MECH_lb/1','MECH_lsat/1'; ...
 'srcPulse/1','PPG_neg/1';       'PPG_neg/1','PPG_one/1';       'PPG_one/1','PPG_cpl/1';    'MECH_c/1','PPG_cpl/2'; ...
 'PPG_cpl/1','PPG_led/1'; ...
 'srcAmb/1','PPG_ambleak/1';     'MECH_lsat/1','PPG_ambleak/2'; ...
 'PPG_ambleak/1','PPG_alc_eps/1';'PPG_ambleak/1','PPG_alc_diff/1'; 'PPG_ambleak/1','PPG_amb2/1'; ...
 'PPG_led/1','PPG_sum_meas/1';   'PPG_alc_eps/1','PPG_sum_meas/2'; 'PPG_alc_diff/1','PPG_sum_meas/3'; ...
 'PPG_led/1','PPG_sum_shot/1';   'PPG_amb2/1','PPG_sum_shot/2';    'PPG_idark/1','PPG_sum_shot/3'; ...
 'PPG_sum_meas/1','PPG_zoh_meas/1'; ...
 'PPG_sum_shot/1','PPG_zoh_shot/1'; 'PPG_zoh_shot/1','PPG_shotgain/1'; 'PPG_shotgain/1','PPG_sqrt/1'; ...
 'PPG_sqrt/1','PPG_shotprod/1';  'PPG_rn_shot/1','PPG_shotprod/2'; ...
 'PPG_zoh_meas/1','PPG_sum_n/1'; 'PPG_shotprod/1','PPG_sum_n/2';   'PPG_rn_afe/1','PPG_sum_n/3'; ...
 'PPG_sum_n/1','PPG_adc/1';      'PPG_adc/1','PPG_round/1';        'PPG_round/1','PPG_sat/1';  'PPG_sat/1','out_ppg/1'; ...
 'srcEcg/1','ECG_sum/1';         'srcArt/1','ECG_sum/2'; ...
 'ECG_pl/1','ECG_plgain/1';      'ECG_plgain/1','ECG_sum/3';    'ECG_rn/1','ECG_sum/4';     'ECG_off/1','ECG_sum/5'; ...
 'ECG_sum/1','ECG_insat/1';      'ECG_insat/1','ECG_hp/1';      'ECG_hp/1','ECG_gain/1';    'ECG_gain/1','ECG_lp/1'; ...
 'ECG_lp/1','ECG_zoh/1';         'ECG_zoh/1','ECG_adc/1';       'ECG_adc/1','ECG_round/1';  'ECG_round/1','ECG_sat/1'; ...
 'ECG_sat/1','out_ecg/1'; ...
 'srcAcc/1','IMU_sum/1';         'IMU_bias/1','IMU_sum/2';      'IMU_rn/1','IMU_sum/3'; ...
 'IMU_sum/1','IMU_aaf/1';        'IMU_aaf/1','IMU_zoh/1';       'IMU_zoh/1','IMU_adc/1';    'IMU_adc/1','IMU_round/1'; ...
 'IMU_round/1','IMU_sat/1';      'IMU_sat/1','out_acc/1'; ...
 'srcEda/1','EDA_recipG/1';      'EDA_recipG/1','EDA_rsum/1'; ...
 'MECH_res/1','EDA_abs/1';       'EDA_abs/1','EDA_km/1';        'EDA_km/1','EDA_one/1';     'EDA_one/1','EDA_rc/1'; ...
 'EDA_rc/1','EDA_rsum/2';        'EDA_rsum/1','EDA_recipR/1';   'EDA_recipR/1','EDA_vexc/1'; ...
 'EDA_vexc/1','EDA_isum/1';      'EDA_rn/1','EDA_isum/2';       'EDA_isum/1','EDA_lp/1';    'EDA_lp/1','EDA_zoh/1'; ...
 'EDA_zoh/1','EDA_adc/1';        'EDA_adc/1','EDA_round/1';     'EDA_round/1','EDA_sat/1';  'EDA_sat/1','out_eda/1'; ...
 'srcTskin/1','TMP_wsk/1';       'srcTamb/1','TMP_wam/1'; ...
 'TMP_wsk/1','TMP_sum/1';        'TMP_wam/1','TMP_sum/2';       'TMP_c0/1','TMP_sum/3'; ...
 'TMP_sum/1','TMP_rc/1';         'TMP_rc/1','TMP_T0/1';         'TMP_T0/1','TMP_zoh/1'; ...
 'TMP_zoh/1','TMP_nsum/1';       'TMP_rn/1','TMP_nsum/2';       'TMP_nsum/1','TMP_adc/1'; ...
 'TMP_adc/1','TMP_round/1';      'TMP_round/1','TMP_sat/1';     'TMP_sat/1','out_temp/1'};
for i = 1:size(C,1)
    add_line(mdl, C{i,1}, C{i,2}, 'autorouting', 'on');
end

% ---- Alt sistemlere grupla ve duzenle ------------------------------------
G = {'MECH_','Strap_Mechanics'; 'PPG_','PPG_AFE_MAX86141'; 'ECG_','ECG_AFE_MAX30003'; 'IMU_','IMU_ICM42688P'; ...
     'EDA_','EDA_AFE_AD5941'; 'TMP_','TEMP_TMP117'};
for i = 1:size(G,1)
    bl = find_system(mdl, 'SearchDepth', 1, 'RegExp', 'on', 'Name', ['^' G{i,1}]);
    h  = cellfun(@(b) get_param(b, 'Handle'), bl);
    Simulink.BlockDiagram.createSubsystem(h, 'Name', G{i,2});
end
try
    for i = 1:size(G,1), Simulink.BlockDiagram.arrangeSystem([mdl '/' G{i,2}]); end
    Simulink.BlockDiagram.arrangeSystem(mdl);
catch err
    warning('Otomatik yerlesim atlandi: %s', err.message);
end

save_system(mdl, slx);
close_system(mdl, 0);
fprintf('Model kaydedildi: %s\n', slx);
end
