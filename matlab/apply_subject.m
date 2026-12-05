function P = apply_subject(P, subj, rec_seed)
%APPLY_SUBJECT  Write subject and record values into the device parameters.

P.skin.f_mel = subj.f_mel;
P.mech.fn    = subj.mech.fn;
P.mech.zeta  = subj.mech.zeta;
P.mech.kc    = subj.mech.kc;
P.mech.kleak = subj.mech.kleak;
P.ecg.R_el   = subj.el.R;
P.ecg.dZ     = subj.el.dZ;
P.ecg.Voff   = subj.el.Voff;
P.imu.bias   = subj.imu_bias;
P.eda.Rc     = subj.el.Rc_eda;
P.eda.km     = subj.eda_km;
P.temp.bias  = subj.temp_bias;

rs = RandStream('mt19937ar', 'Seed', 500000 + rec_seed);
P.env.f_mains = P.env.f_mains * (1 + 2e-4*randn(rs));   % mains frequency deviation

b = 100*rec_seed;
P.seed.ppg_shot = b + [11 12 13];
P.seed.ppg_afe  = b + [21 22 23];
P.seed.ecg      = b + 31;
P.seed.imu      = b + [41 42 43];
P.seed.eda      = b + 51;
P.seed.temp     = b + 61;
end
