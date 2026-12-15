function [in, P] = make_siminput(mdl, P, S)
%MAKE_SIMINPUT  Bir kayit icin Simulink.SimulationInput (sim / parsim ile kullanilir).
%   Sicaklik sensoru kayit basinda isil dengede kabul edilir (P.d.temp_T0).

P.d.temp_T0 = P.temp.w_skin*S.tskin(1) + (1 - P.temp.w_skin)*S.tamb(1) + P.temp.dT_self + P.temp.bias;

in = Simulink.SimulationInput(mdl);
in = in.setVariable('P', P);
in = in.setVariable('src_pulse',   timeseries(S.pulse,   S.t));
in = in.setVariable('src_acc',     timeseries(S.acc,     S.t));
in = in.setVariable('src_amb',     timeseries(S.amb,     S.t));
in = in.setVariable('src_ecg',     timeseries(S.ecg,     S.t));
in = in.setVariable('src_ecg_art', timeseries(S.ecg_art, S.t));
in = in.setVariable('src_eda',     timeseries(S.eda,     S.t));
in = in.setVariable('src_tskin',   timeseries(S.tskin,   S.t));
in = in.setVariable('src_tamb',    timeseries(S.tamb,    S.t));
in = in.setVariable('src_dir',     timeseries(S.dir,     S.t));
in = in.setVariable('src_kc',      timeseries(S.kc,      S.t));
in = in.setModelParameter('StopTime', num2str(S.t(end), 17));
end
