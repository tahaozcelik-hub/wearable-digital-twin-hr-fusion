"""Revision: comparison of signal statistics of simulated and real recordings (measures not used in the calibration).

    python -I scripts/rev_signal_stats.py            compute (cache: runs/revision_r1/signal_stats.npz) and plot
    python -I scripts/rev_signal_stats.py --plot     plot only

The same processing is applied to the three datasets (simulation: every 6th recording; PPG-DaLiA; WESAD); the PPG is in
the form seen by the networks (100 Hz, 0.5-4 Hz). Beat times are the known ones in the simulation and the R peaks of the
ECG in the real data.
  (a) pulse shape        : mean of the PPG phased by the R-R interval within sedentary windows; window templates are
                           aligned by circular shift (in the real data the clocks of wrist and chest device are not
                           synchronised at sub-beat precision), subject templates are aligned to a common reference
  (b) amplitude          : distribution of the PPG samples, z-scored per window (sedentary / moving)
  (c) beat intervals     : distribution of the R-R intervals
  (d) short-term HRV     : distribution of RMSSD per window (sedentary windows)
  (e) cross-channel 1    : share of the PPG band power around the dominant frequency of the acceleration and its second
                           harmonic, by movement intensity
  (f) cross-channel 2    : Spearman correlation between heart rate and movement intensity per subject
Output: figures/fig09_signal_statistics.png/.pdf, runs/revision_r1/signal_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.signal import butter, resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import kurtosis, skew, spearmanr  # noqa: E402

from twin.ecg import detect_rpeaks, window_hr  # noqa: E402
from twin.metrics import multiple_coherence, window_metrics  # noqa: E402
from twin.real_io import dalia_ids, load_dalia, load_wesad, wesad_ids  # noqa: E402
from twin.sim_io import load_sim_record  # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / "runs" / "revision_r1"
SOS = butter(2, (0.5, 4.0), btype="bandpass", fs=100.0, output="sos")
EDGES = np.array([0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.30, 0.60, np.inf])      # Bolum 3.5 ile ayni kutular
STILL, MOVING = 0.02, 0.08                                # g
AMP_E = np.linspace(-4, 4, 81)
RR_E = np.linspace(0.3, 1.5, 61)
NPH = 64


def analyse(ppg_raw: np.ndarray, fs_ppg: float, acc_g: np.ndarray, fs_acc: float, beats: np.ndarray, t0: np.ndarray) -> dict:
    """Tek kayit. ppg_raw: suzulmemis PPG (fs_ppg); beats: R tepesi zamanlari (s)."""
    p = sosfiltfilt(SOS, ppg_raw.astype(np.float64) if fs_ppg == 100.0 else resample_poly(ppg_raw.astype(np.float64), 25, 16))
    hr, _ = window_hr(beats, t0)
    ok = np.isfinite(hr) & (np.round(t0 * 100).astype(int) + 800 <= len(p)) & (np.round(t0 * fs_acc).astype(int) + int(8 * fs_acc) <= len(acc_g))
    t0, hr = t0[ok], hr[ok]
    m = window_metrics(ppg_raw, fs_ppg, acc_g, fs_acc, t0, hr.astype(np.float64))
    ar = m["a_rms"]
    w = p[np.round(t0 * 100).astype(int)[:, None] + np.arange(800)[None, :]]
    z = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-9)
    still, mov = ar < STILL, ar >= MOVING
    rr = np.diff(beats)
    med = np.array([np.median(rr[max(0, i - 4):i + 5]) for i in range(len(rr))]) if len(rr) else rr
    v = (rr >= 0.3) & (rr <= 2.0) & (np.abs(rr - med) <= 0.3 * med)
    # pencere basina RMSSD: pencere icinde biten, ardisik ve gecerli iki araligin farki
    rmssd = np.full(len(t0), np.nan)
    d2, dv, te = np.diff(rr) ** 2, v[1:] & v[:-1], beats[2:]
    c2, cn = np.r_[0, np.cumsum(np.where(dv, d2, 0))], np.r_[0, np.cumsum(dv)]
    a, b = np.searchsorted(te, t0, "left"), np.searchsorted(te, t0 + 8.0, "left")
    n = cn[b] - cn[a]
    rmssd[n >= 4] = 1000 * np.sqrt((c2[b] - c2[a])[n >= 4] / n[n >= 4])
    # hareketsiz pencerelerdeki vurular: faz ekseninde yeniden ornekleme
    wt = []                                               # hareketsiz pencere basina sablon (en az 5 gecerli vuru), 4 s'de bir pencere
    tax = np.arange(len(p)) / 100.0
    for s in t0[still][::2]:
        k = np.flatnonzero((beats[:-1] >= s) & (beats[1:] <= s + 8.0) & v)
        if len(k) >= 5:
            tt = beats[k][:, None] + rr[k][:, None] * (np.arange(NPH) / NPH)[None, :]
            seg = np.interp(tt.ravel(), tax, p).reshape(len(k), NPH).mean(0)
            wt.append((seg - seg.mean()) / (seg.std() + 1e-9))
    wt = np.array(wt).reshape(-1, NPH)
    return {"a_rms": ar, "hr": hr, "rmssd": rmssd, "Xc": m["Xc"], "Ac": m["Ac"], "snr_db": m["snr_db"], "p_acc": m["p_acc"],
            "skew": skew(z, axis=1), "kurt": kurtosis(z, axis=1),
            "amp_still": np.histogram(z[still], AMP_E)[0], "amp_mov": np.histogram(z[mov], AMP_E)[0],
            "rr_hist": np.histogram(rr[v], RR_E)[0], "wt": wt}


def align(T: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Satirlari, ref ile dairesel capraz korelasyonu en buyuk yapan kaydirmayla hizalar."""
    c = np.fft.irfft(np.fft.rfft(T, axis=1) * np.conj(np.fft.rfft(ref))[None, :], n=T.shape[1], axis=1)
    return np.stack([np.roll(t, -int(k)) for t, k in zip(T, c.argmax(1))])


def template(T: np.ndarray) -> np.ndarray:
    a = align(T, T[0])
    for _ in range(2):
        a = align(T, a.mean(0))
    m = a.mean(0)
    return (m - m.mean()) / (m.std() + 1e-9)


def collect() -> dict:
    D = {}
    # ---- simulasyon (her 6. kayit: denek basina iki kayit)
    parts, subj = [], []
    for f in sorted((ROOT / "data" / "sim_v2").glob("sim_s*_r*.mat"))[::6]:
        r = load_sim_record(f)
        dur = len(r["ppg"]) / r["fs"]["ppg"]
        li = lambda t: np.round((t + 4.0) * r["lab_fs"]).astype(int).clip(0, len(r["act"]) - 1)
        t0 = np.arange(6.0, dur - 8.0, 2.0)
        t0 = t0[r["act"][li(t0)] != 2]                    # kosu gercek veri kumelerinde yok
        parts.append(analyse(r["ppg"][:, 0], r["fs"]["ppg"], r["acc"].astype(np.float64) / 4096.0, r["fs"]["acc"], r["beat_t"], t0))
        subj.append(r["subject"])
    D["sim"] = (parts, np.array(subj))
    print("  simulasyon:", len(parts), "kayit", flush=True)
    # ---- PPG-DaLiA
    root = ROOT / "data" / "real" / "ppg_dalia" / "PPG_FieldStudy"
    parts, subj = [], []
    for s in dalia_ids(root):
        r = load_dalia(root, s)
        acc = r["acc"].astype(np.float64)
        acc = acc / 64.0 if np.median(np.linalg.norm(acc, axis=1)) > 8 else acc
        t0 = 2.0 * np.arange(int((len(r["ppg"]) / 64.0 - 8.0) // 2.0) + 1)
        parts.append(analyse(r["ppg"][:, 0], 64.0, acc, 32.0, np.sort(r["rpeaks"].astype(np.float64)) / 700.0, t0))
        subj.append(s)
    D["dalia"] = (parts, np.array(subj))
    print("  PPG-DaLiA:", len(parts), "denek", flush=True)
    # ---- WESAD
    root = ROOT / "data" / "real" / "wesad" / "WESAD"
    parts, subj = [], []
    for s in wesad_ids(root):
        r = load_wesad(root, s)
        acc = r["acc"].astype(np.float64)
        acc = acc / 64.0 if np.median(np.linalg.norm(acc, axis=1)) > 8 else acc
        t0 = 2.0 * np.arange(int((len(r["ecg"]) / 700.0 - 8.0) // 2.0) + 1)
        parts.append(analyse(r["ppg"][:, 0], 64.0, acc, 32.0, detect_rpeaks(r["ecg"], 700.0) / 700.0, t0))
        subj.append(s)
    D["wesad"] = (parts, np.array(subj))
    print("  WESAD:", len(parts), "denek", flush=True)

    S = {}
    for name, (parts, subj) in D.items():
        ids = np.unique(subj)
        cat = lambda k: np.concatenate([p[k] for p in parts])
        ar, hr, sj = cat("a_rms"), cat("hr"), np.concatenate([np.full(len(p["hr"]), s) for p, s in zip(parts, subj)])
        Xc, Ac = cat("Xc"), cat("Ac")
        b = np.digitize(ar, EDGES) - 1
        coh, nwin = [], []
        for i in range(len(EDGES) - 1):                   # denek bazinda tutarlilik, pencere sayisiyla agirlikli (Bolum 3.5 ile ayni)
            num = den = 0.0
            for s in ids:
                k = (b == i) & (sj == s)
                if k.sum() >= 60:
                    num += k.sum() * multiple_coherence(Xc[k], Ac[k]); den += k.sum()
            coh.append(num / den if den else np.nan); nwin.append(int((b == i).sum()))
        wts = [np.concatenate([p["wt"] for p, s_ in zip(parts, subj) if s_ == s]) for s in ids]
        nb = np.array([len(w) for w in wts])
        tm = np.array([template(w) if len(w) >= 10 else np.zeros(NPH) for w in wts])
        pa = cat("p_acc")
        pq = np.array([np.percentile(pa[b == i], [25, 50, 75]) if (b == i).sum() >= 200 else [np.nan] * 3 for i in range(len(EDGES) - 1)])
        rho = np.array([spearmanr(hr[sj == s], ar[sj == s]).statistic for s in ids])
        rm, still = cat("rmssd"), ar < STILL
        S[name] = {"tmpl": tm[nb >= 10], "p_acc": pq, "amp_still": sum(p["amp_still"] for p in parts), "amp_mov": sum(p["amp_mov"] for p in parts),
                   "rr_hist": sum(p["rr_hist"] for p in parts), "rmssd_still": rm[still & np.isfinite(rm)],
                   "coh": np.array(coh), "nwin": np.array(nwin), "rho": rho,
                   "skew_still": cat("skew")[still], "kurt_still": cat("kurt")[still], "skew_mov": cat("skew")[ar >= MOVING],
                   "kurt_mov": cat("kurt")[ar >= MOVING], "n_windows": len(hr), "n_subjects": len(ids),
                   "share_still": float(still.mean()), "share_mov": float((ar >= MOVING).mean())}
    # denek sablonlarini ortak referansa hizala: once simulasyon kendi icinde, sonra tum kumeler simulasyon ortalamasina
    ref = template(S["sim"]["tmpl"])
    k0 = int(np.argmin(ref))                              # gosterim: nabzin dip noktasi faz 0'da
    for name in S:
        S[name]["tmpl"] = np.roll(align(S[name]["tmpl"], ref), -k0, axis=1)
    return S


def plot(S: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import make_figures as MF
    C = {"sim": (MF.BLUE, "Simulation (digital twin)", "o"), "dalia": (MF.ORANGE, "PPG-DaLiA", "s"), "wesad": (MF.AQUA, "WESAD", "^")}
    fig, axs = plt.subplots(2, 3, figsize=(MF.W, 4.6))
    ax = axs[0, 0]                                         # (a) nabiz bicimi
    ph = np.arange(NPH) / NPH
    for k, (c, lab, _) in C.items():
        q = np.percentile(S[k]["tmpl"], [25, 50, 75], axis=0)
        ax.fill_between(ph, q[0], q[2], color=c, alpha=0.18, linewidth=0)
        ax.plot(ph, q[1], color=c)
    ax.set_xlabel("Cardiac phase (fraction of beat)"); ax.set_ylabel("PPG, z-scored")
    ax.set_xlim(0, 1); MF.panel(ax, "a", "Pulse shape at rest")
    ax = axs[0, 1]                                         # (b) genlik dagilimi
    xc = 0.5 * (AMP_E[1:] + AMP_E[:-1])
    for k, (c, lab, _) in C.items():
        for key, ls in (("amp_still", "-"), ("amp_mov", (0, (3, 1.5)))):
            h = S[k][key] / S[k][key].sum() / (AMP_E[1] - AMP_E[0])
            ax.plot(xc, h, color=c, linestyle=ls, linewidth=1.2)
    ax.plot([], [], color=MF.INK2, linestyle="-", linewidth=1.2, label="at rest")
    ax.plot([], [], color=MF.INK2, linestyle=(0, (3, 1.5)), linewidth=1.2, label="moving")
    ax.legend(loc="upper right", handlelength=1.8)
    ax.set_xlabel("PPG amplitude, z-scored per window"); ax.set_ylabel("Probability density"); ax.set_xlim(-3.5, 3.5); ax.set_ylim(0)
    MF.panel(ax, "b", "Amplitude distribution")
    ax = axs[0, 2]                                         # (c) R-R araliklari
    for k, (c, lab, _) in C.items():
        h = S[k]["rr_hist"] / S[k]["rr_hist"].sum() / (RR_E[1] - RR_E[0])
        ax.stairs(h, RR_E, color=c, linewidth=1.3)
    ax.set_xlabel("Beat-to-beat interval (s)"); ax.set_ylabel("Probability density"); ax.set_xlim(0.3, 1.5); ax.set_ylim(0)
    MF.panel(ax, "c", "Interval distribution")
    ax = axs[1, 0]                                         # (d) RMSSD
    e = np.logspace(np.log10(2), np.log10(300), 41)
    for k, (c, lab, _) in C.items():
        h, _ = np.histogram(S[k]["rmssd_still"], e)
        ax.stairs(h / h.sum(), e, color=c, linewidth=1.3)
    ax.set_xscale("log"); ax.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    ax.set_xlabel("RMSSD per 8 s window at rest (ms)"); ax.set_ylabel("Share of windows"); ax.set_ylim(0)
    MF.panel(ax, "d", "Short-term variability")
    ax = axs[1, 1]                                         # (e) PPG-ivme tutarliligi
    x = np.arange(len(EDGES) - 1)
    for k, (c, lab, mk) in C.items():
        q = S[k]["p_acc"]
        dx = {"sim": -0.12, "dalia": 0.0, "wesad": 0.12}[k]
        ax.plot(x, q[:, 1], color=c, marker=mk)
    ax.set_xticks(x, [f"{EDGES[i]:g}–{EDGES[i + 1]:g}" if np.isfinite(EDGES[i + 1]) else f">{EDGES[i]:g}" for i in x], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Dynamic wrist acceleration, RMS (g)"); ax.set_ylabel("Share of PPG power at the\ndominant ACC frequency"); ax.set_ylim(0)
    MF.panel(ax, "e", "PPG–ACC dependence")
    ax = axs[1, 2]                                         # (f) HR - hareket korelasyonu
    rs = np.random.RandomState(0)
    for i, (k, (c, lab, mk)) in enumerate(C.items()):
        r = S[k]["rho"]
        ax.scatter(i + 0.16 * (rs.rand(len(r)) - 0.5) * 2, r, s=7, color=c, alpha=0.55, linewidths=0)
        q = np.percentile(r, [25, 50, 75])
        ax.plot([i - 0.28, i + 0.28], [q[1], q[1]], color=MF.INK, linewidth=1.4)
        ax.plot([i, i], [q[0], q[2]], color=MF.INK, linewidth=0.9)
    ax.axhline(0, color=MF.NEUTRAL, linewidth=0.6)
    ax.set_xticks(range(3), ["Simulation", "DaLiA", "WESAD"]); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Spearman ρ per subject:\nheart rate vs. acceleration", labelpad=1)
    MF.panel(ax, "f", "Heart rate–motion coupling")
    axs[0, 0].legend(handles=[plt.Line2D([], [], color=c, label=lab.replace(" (digital twin)", "")) for c, lab, _ in C.values()],
                     loc="lower center", handlelength=1.2, fontsize=6.8, borderaxespad=0.2)
    fig.subplots_adjust(wspace=0.5, hspace=0.62)
    MF.save(fig, "fig09_signal_statistics")


def main() -> None:
    f = OUT / "signal_stats.npz"
    if "--plot" in sys.argv and f.exists():
        z = np.load(f, allow_pickle=True)
        S = {k: z[k].item() for k in z.files}
    else:
        S = collect()
        np.savez(f, **{k: np.array(v, dtype=object) for k, v in S.items()})
    summ = {}
    for k, s in S.items():
        summ[k] = {"n_windows": s["n_windows"], "n_subjects": s["n_subjects"], "share_still": s["share_still"], "share_moving": s["share_mov"],
                   "skew_still_median": float(np.median(s["skew_still"])), "kurt_still_median": float(np.median(s["kurt_still"])),
                   "skew_moving_median": float(np.median(s["skew_mov"])), "kurt_moving_median": float(np.median(s["kurt_mov"])),
                   "rr_median_s": float(np.interp(0.5, np.cumsum(s["rr_hist"]) / s["rr_hist"].sum(), RR_E[1:])),
                   "rmssd_still_ms": [float(v) for v in np.percentile(s["rmssd_still"], [25, 50, 75])],
                   "p_acc_median_by_bin": [None if not np.isfinite(v) else float(v) for v in s["p_acc"][:, 1]],
                   "windows_by_bin": [int(n) for n in s["nwin"]],
                   "rho_hr_acc": [float(v) for v in np.percentile(s["rho"], [25, 50, 75])],
                   "template_subjects": int(len(s["tmpl"]))}
        print(k, json.dumps(summ[k]))
    tm = {k: np.median(S[k]["tmpl"], axis=0) for k in S}
    summ["template_corr"] = {f"sim_{k}": float(np.corrcoef(tm["sim"], tm[k])[0, 1]) for k in ("dalia", "wesad")} | \
                            {"dalia_wesad": float(np.corrcoef(tm["dalia"], tm["wesad"])[0, 1])}
    def harm(t):                                          # kaydirmadan bagimsiz bicim olcusu: 2. harmonik / temel genlik orani ve goreli faz
        F = np.fft.rfft(t)
        return {"h2_h1": float(abs(F[2]) / abs(F[1])), "h3_h1": float(abs(F[3]) / abs(F[1])),
                "phase21_deg": float(np.degrees(np.angle(F[2] * np.conj(F[1]) ** 2)))}
    summ["template_harmonics"] = {k: harm(tm[k]) for k in S}
    c = lambda a, b: float(np.max(np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n=len(a))) / (np.linalg.norm(a - a.mean()) * np.linalg.norm(b - b.mean())))
    summ["template_corr_inverted"] = {f"sim_{k}": c(-(tm["sim"] - tm["sim"].mean()), tm[k] - tm[k].mean()) for k in ("dalia", "wesad")}
    print("sablon korelasyonu:", summ["template_corr"], "| ters polarite:", summ["template_corr_inverted"])
    print("harmonikler:", summ["template_harmonics"])
    (OUT / "signal_stats.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    plot(S)


if __name__ == "__main__":
    main()
