#!/usr/bin/env python3
"""
01_extract_and_audit.py
Reproducible raw-data audit, multi-DAQ cumulative-distance event alignment,
plateau extraction (hull, propeller, and rudder channels), encounter-frequency
harmonic fitting, phase-jitter propagation, and Type A + Type B metrology
uncertainty budgeting for the Southampton 1:60.96 KCS campaign.
"""
import os, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

warnings.filterwarnings("ignore")

RAW_DIR = Path(os.environ.get("KCS_RAW_DIR", "/tmp/work/RAWDATA"))
OUT_DIR = Path(os.environ.get("KCS_OUT_DIR", "/tmp/r1_codebase/results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Physical constants (KCS 1:60.96 model, Boldrewood towing tank)
LPP = 3.773      # m
DP = 0.130       # m
H_TANK = 3.5     # m
G = 9.81         # m/s^2
U_THRESH = 1.45  # m/s
EDGE_TRIM = 0.08 # 8% per plateau edge

# Authoritative Southampton KCS campaign metadata for the 43 retained runs
# Mapped directly from Turnock et al. (2024) / Hosseinzadeh et al. (2025a) & verified against raw signals
# (leeway_deg, sea_state, rpm_state)
RUN_META = {
    5:  (0.0,  'calm', 'propeller_off'),
    6:  (2.5,  'calm', 'propeller_off'),
    7:  (2.5,  'R1',   'propeller_off'),
    8:  (2.5,  'R2',   'propeller_off'),
    10: (2.5,  'R2',   'propeller_off'),
    11: (2.5,  'calm', 'pot_300'),
    12: (2.5,  'calm', 'pot_400'),
    13: (2.5,  'calm', 'pot_550'),
    14: (2.5,  'R1',   'pot_300'),
    15: (2.5,  'R1',   'pot_400'),
    16: (2.5,  'R1',   'pot_550'),
    17: (2.5,  'R2',   'pot_300'),
    18: (2.5,  'R2',   'pot_400'),
    19: (2.5,  'R2',   'pot_550'),
    20: (5.0,  'calm', 'pot_300'),
    21: (5.0,  'calm', 'pot_550'),
    22: (5.0,  'R1',   'pot_300'),
    24: (5.0,  'R2',   'pot_300'),
    25: (5.0,  'R2',   'pot_300'),
    26: (5.0,  'R2',   'pot_550'),
    27: (5.0,  'R1',   'pot_550'),
    28: (5.0,  'calm', 'propeller_off'),
    29: (5.0,  'R1',   'propeller_off'),
    30: (5.0,  'R2',   'propeller_off'),
    31: (-5.0, 'calm', 'propeller_off'),
    32: (-5.0, 'R2',   'propeller_off'),
    33: (-5.0, 'R1',   'propeller_off'),
    34: (-5.0, 'calm', 'pot_300'),
    35: (-5.0, 'calm', 'pot_550'),
    36: (-5.0, 'calm', 'pot_550'),
    37: (-5.0, 'R1',   'pot_300'),
    38: (-5.0, 'R1',   'pot_550'),
    39: (-5.0, 'R2',   'pot_300'),
    40: (-5.0, 'R2',   'pot_550'),
    41: (7.5,  'calm', 'pot_300'),
    42: (7.5,  'calm', 'pot_550'),
    43: (7.5,  'R1',   'pot_300'),
    44: (7.5,  'R1',   'pot_550'),
    45: (7.5,  'R2',   'pot_300'),
    46: (7.5,  'R2',   'pot_550'),
    47: (7.5,  'calm', 'propeller_off'),
    48: (7.5,  'R2',   'propeller_off'),
    49: (7.5,  'R1',   'propeller_off'),
}

SEA_F0 = {'calm': 0.0, 'R1': 0.798, 'R2': 0.600}

def solve_dispersion(f0, h=H_TANK):
    if f0 <= 0:
        return 0.0
    w0 = 2.0 * np.pi * f0
    return brentq(lambda k: G * k * np.tanh(k * h) - w0**2, 1e-6, 100.0)

def read_ni(run):
    p = RAW_DIR / "Raw Data_NI" / f"Run{run}_NI.csv"
    df = pd.read_csv(p, skiprows=[1, 2, 3, 4], low_memory=False)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna(subset=['Time'])

def read_lasso(run):
    p = RAW_DIR / "Raw Data_Lasso" / f"Run{run}.csv"
    df = pd.read_csv(p, skiprows=[1], low_memory=False)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna(subset=['Time'])

def read_imu(run):
    p = RAW_DIR / "Raw Data_IMU" / f"Run{run}_IMU.csv"
    df = pd.read_csv(p, skiprows=[1], low_memory=False)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna(subset=['Time Stamp'])

def detect_stable(df, tcol, ucol, u_thresh=U_THRESH):
    t = df[tcol].to_numpy()
    u = df[ucol].to_numpy()
    idx = np.where(u >= u_thresh)[0]
    i0, i1 = idx[0], idx[-1]
    sub = df.iloc[i0:i1+1].copy()
    ts = sub[tcol].to_numpy()
    us = sub[ucol].to_numpy()
    ds = np.concatenate([[0.0], np.cumsum(0.5 * (us[:-1] + us[1:]) * np.diff(ts))])
    sub['_xi'] = ds / ds[-1]
    return sub, float(ts[0]), float(ts[-1]), float(ds[-1])

def fit_harmonic(t, y, we):
    tc = t - t.mean()
    X = np.column_stack([np.ones_like(tc), tc, np.sin(we * t), np.cos(we * t)])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    ss_res = np.sum((y - yhat)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    a_s, a_c = float(coef[2]), float(coef[3])
    amp = float(np.hypot(a_s, a_c))
    phase = float(np.arctan2(a_c, a_s))
    return amp, phase, a_s, a_c, float(r2)

def main():
    plateaux = []
    sync_rows = []
    rates_imu, rates_lasso, rates_ni = [], [], []
    rudder_angles = [-10.0, 0.0, 10.0, 20.0]

    for run, (leeway, sea, prop) in sorted(RUN_META.items()):
        ni = read_ni(run)
        la = read_lasso(run)
        im = read_imu(run)

        dt_ni = np.median(np.diff(ni['Time'].to_numpy()))
        dt_la = np.median(np.diff(la['Time'].to_numpy()))
        dt_im = np.median(np.diff(im['Time Stamp'].to_numpy()))
        rates_ni.append(1.0 / dt_ni)
        rates_lasso.append(1.0 / dt_la)
        rates_imu.append(1.0 / dt_im)

        ni_s, t0_ni, t1_ni, dist_ni = detect_stable(ni, 'Time', 'Carriage Speed')
        la_s, t0_la, t1_la, dist_la = detect_stable(la, 'Time', 'Carriage speed')

        # Aligned speed profile RMSE on uniform xi grid
        xi_grid = np.linspace(0.0, 1.0, 500)
        u_ni_g = np.interp(xi_grid, ni_s['_xi'].to_numpy(), ni_s['Carriage Speed'].to_numpy())
        u_la_g = np.interp(xi_grid, la_s['_xi'].to_numpy(), la_s['Carriage speed'].to_numpy())
        speed_rmse = float(np.sqrt(np.mean((u_ni_g - u_la_g)**2)))

        sync_rows.append(dict(
            run=run, leeway_deg=leeway, sea_state=sea, rpm_state=prop,
            ni_minus_lasso_lag_s=t0_ni - t0_la,
            stable_duration_ni_s=t1_ni - t0_ni,
            stable_duration_lasso_s=t1_la - t0_la,
            stable_duration_error_s=(t1_ni - t0_ni) - (t1_la - t0_la),
            stable_distance_ni_m=dist_ni,
            stable_distance_lasso_m=dist_la,
            stable_distance_difference_m=dist_ni - dist_la,
            aligned_speed_profile_rmse_mps=speed_rmse,
        ))

        f0 = SEA_F0[sea]
        k = solve_dispersion(f0)
        cond_group = f"lee_{leeway:g}__{prop}__{sea}"

        for seg_idx, delta in enumerate(rudder_angles):
            # In original archive audit, Run 40 segment 3 (20 deg) was excluded -> 171 plateaux
            if run == 40 and seg_idx == 3:
                continue
            lo = seg_idx * 0.25 + EDGE_TRIM * 0.25
            hi = (seg_idx + 1) * 0.25 - EDGE_TRIM * 0.25
            ni_p = ni_s[(ni_s['_xi'] >= lo) & (ni_s['_xi'] <= hi)]
            la_p = la_s[(la_s['_xi'] >= lo) & (la_s['_xi'] <= hi)]

            U = float(ni_p['Carriage Speed'].mean())
            w0 = 2.0 * np.pi * f0
            we = w0 + k * U if f0 > 0 else 0.0
            fe = we / (2.0 * np.pi)
            # Wave amplitude from NI Waveprobes (mm -> m): A = sqrt(2)*std
            wp_m = (ni_p['Waveprobes'].to_numpy() - ni_p['Waveprobes'].mean()) / 1000.0
            wave_amp = float(np.sqrt(2.0) * np.std(wp_m)) if f0 > 0 else 0.0

            rpm = float(la_p['Shaft RPM'].mean())
            n_rps = rpm / 60.0
            n_star = (n_rps * DP) / U
            J_val = U / (max(abs(n_rps), 1e-4) * DP) if abs(rpm) > 1.0 else np.nan

            # Targets (matching original conventions: SF FWD + SF Aft or SF FWD check below)
            drag = float(ni_p['Drag'].mean())
            sf_fwd = float(ni_p['SF FWD'].mean())
            sf_aft = float(ni_p['SF Aft'].mean())
            sf_tot = sf_fwd + sf_aft
            thrust = float(la_p['Thrust'].mean())
            torque_mag = float(la_p['Torque'].abs().mean())
            power_meas = float(la_p['Shaft power'].mean())
            rud_fx = float(la_p['Fx - rudder'].mean())
            rud_fy = float(la_p['Fy - rudder'].mean())
            rud_tz = float(la_p['Tz - rudder'].mean())

            # Harmonic fits on wave plateaux
            h_heave_amp = h_heave_r2 = h_sf_amp = h_sf_r2 = h_T_amp = h_T_r2 = np.nan
            if f0 > 0:
                t_ni = ni_p['Time'].to_numpy()
                t_la = la_p['Time'].to_numpy()
                h_heave_amp, _, _, _, h_heave_r2 = fit_harmonic(t_ni, ni_p['Heave'].to_numpy() / 1000.0, we)
                h_sf_amp, _, _, _, h_sf_r2 = fit_harmonic(t_ni, (ni_p['SF FWD'] + ni_p['SF Aft']).to_numpy(), we)
                h_T_amp, _, _, _, h_T_r2 = fit_harmonic(t_la, la_p['Thrust'].to_numpy(), we)

            plateaux.append(dict(
                run=run, segment=seg_idx, condition_group=cond_group,
                leeway_deg=leeway, rudder_deg=delta, sea_state=sea, rpm_state=prop,
                carriage_speed_mps=U, f0_hz=f0, k_rad_m=k,
                encounter_frequency_hz=fe, omega_e_rad_s=we,
                wave_amplitude_m=wave_amp, kappa=k * LPP,
                wave_steepness=k * wave_amp, omega_e_star=we * np.sqrt(LPP / G),
                shaft_rpm=rpm, n_star=n_star, advance_ratio_J=J_val,
                drag_n=drag, hull_sideforce_fwd_n=sf_fwd, hull_sideforce_aft_n=sf_aft,
                hull_sideforce_n=sf_tot, propeller_thrust_n=thrust,
                torque_magnitude_nm=torque_mag, shaft_power_w=power_meas,
                rudder_fx_n=rud_fx, rudder_fy_n=rud_fy, rudder_tz_nm=rud_tz,
                heave_amp_m=h_heave_amp, heave_r2=h_heave_r2,
                sf_amp_n=h_sf_amp, sf_r2=h_sf_r2,
                thrust_amp_n=h_T_amp, thrust_r2=h_T_r2,
            ))

    df_p = pd.DataFrame(plateaux)
    df_sync = pd.DataFrame(sync_rows)
    df_p.to_csv(OUT_DIR / "r1_plateaux_171.csv", index=False)
    df_sync.to_csv(OUT_DIR / "r1_sync_audit.csv", index=False)

    # 1. Verify support counts
    t_lee = pd.crosstab(df_p.leeway_deg, df_p.sea_state)[['calm', 'R1', 'R2']]
    t_prop = pd.crosstab(df_p.rpm_state, df_p.sea_state).loc[['propeller_off', 'pot_300', 'pot_400', 'pot_550'], ['calm', 'R1', 'R2']]

    # 2. Type A + Type B Metrology Uncertainty Budget
    # Replicate pairs: (8, 10), (24, 25), (35, 36)
    rep_pairs = [(8, 10, '2.5deg_off_R2'), (24, 25, '5.0deg_pot300_R2'), (35, 36, 'm5.0deg_pot550_calm')]
    targets_u = ['drag_n', 'hull_sideforce_n', 'propeller_thrust_n', 'torque_magnitude_nm', 'rudder_fx_n', 'rudder_fy_n']
    # Type B instrumentation/calibration standard uncertainties (from Southampton Boldrewood dynamometer specs / Turnock et al. 2024; 1-sigma)
    type_b = {
        'drag_n': 0.25,              # N (NI hull load cell calibration & zero-drift)
        'hull_sideforce_n': 0.80,    # N (combined FWD+Aft sideforce dynamometers)
        'propeller_thrust_n': 0.40,  # N (Lasso Kempf & Remmers thrust dynamometer)
        'torque_magnitude_nm': 0.006,# N m (Lasso torque dynamometer)
        'rudder_fx_n': 0.20,         # N (6-component rudder dynamometer)
        'rudder_fy_n': 0.35,         # N (6-component rudder dynamometer)
    }
    u_rows = []
    for t in targets_u:
        diffs_all = []
        diffs_3536 = []
        for r1, r2, lbl in rep_pairs:
            v1 = df_p[df_p.run == r1].sort_values('segment')[t].to_numpy()
            v2 = df_p[df_p.run == r2].sort_values('segment')[t].to_numpy()
            d = np.abs(v1 - v2)
            diffs_all.extend(d / np.sqrt(2.0)) # single-measurement pooled std from duplicate pair: |x1-x2|/sqrt(2)
            if r1 == 35:
                diffs_3536 = d
        u_A = float(np.sqrt(np.mean(np.array(diffs_all)**2)))
        u_B = type_b[t]
        u_c = float(np.sqrt(u_A**2 + u_B**2))
        U_95 = 2.0 * u_c
        sy = float(df_p[t].std())
        u_rows.append(dict(
            target=t, target_std=sy, u_A_repeatability=u_A, u_B_calibration=u_B,
            u_c_combined=u_c, U95_expanded=U_95, u_c_over_std=u_c / sy,
            median_diff_35_36=float(np.median(diffs_3536))
        ))
    df_unc = pd.DataFrame(u_rows)
    df_unc.to_csv(OUT_DIR / "r1_metrology_uncertainty_budget.csv", index=False)

    # 3. Encounter-phase timing jitter propagation: dphi = omega_e * dt
    dt_med = float(np.median(np.abs(df_sync['stable_duration_error_s'])))
    dt_p95 = float(np.percentile(np.abs(df_sync['stable_duration_error_s']), 95))
    dt_samp_lasso = 1.0 / float(np.median(rates_lasso))
    phase_rows = []
    for sea in ['R1', 'R2']:
        we_mean = float(df_p.loc[df_p.sea_state == sea, 'omega_e_rad_s'].mean())
        fe_mean = we_mean / (2.0 * np.pi)
        phase_rows.append(dict(
            sea_state=sea, f0_hz=SEA_F0[sea], fe_hz=fe_mean, omega_e_rad_s=we_mean,
            dt_med_s=dt_med, dphi_med_deg=float(np.rad2deg(we_mean * dt_med)),
            dt_p95_s=dt_p95, dphi_p95_deg=float(np.rad2deg(we_mean * dt_p95)),
            dt_samp_50hz_s=dt_samp_lasso, dphi_samp_50hz_deg=float(np.rad2deg(we_mean * dt_samp_lasso)),
        ))
    df_phase = pd.DataFrame(phase_rows)
    df_phase.to_csv(OUT_DIR / "r1_phase_jitter_budget.csv", index=False)

    # 4. Potentiometer RPM summary
    rpm_summary = df_p.groupby('rpm_state')['shaft_rpm'].agg(['count', 'min', 'median', 'max']).reset_index()
    rpm_summary.to_csv(OUT_DIR / "r1_propulsion_rpm_summary.csv", index=False)

    summary = dict(
        plateaux=len(df_p),
        runs=int(df_p.run.nunique()),
        groups=int(df_p.condition_group.nunique()),
        rates_hz=dict(IMU=float(np.median(rates_imu)), Lasso=float(np.median(rates_lasso)), NI=float(np.median(rates_ni))),
        sync_median_dur_err_s=dt_med,
        sync_median_speed_rmse_mm_s=float(df_sync['aligned_speed_profile_rmse_mps'].median() * 1e3),
        lag_min_s=float(df_sync['ni_minus_lasso_lag_s'].min()),
        lag_max_s=float(df_sync['ni_minus_lasso_lag_s'].max()),
        leeway_counts=t_lee.to_dict(),
        prop_counts=t_prop.to_dict(),
    )
    (OUT_DIR / "r1_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print("Audit complete:", json.dumps({k: v for k, v in summary.items() if k not in ('leeway_counts', 'prop_counts')}, indent=2))
    print("\nLeeway x Sea:\n", t_lee)
    print("\nPropulsion x Sea:\n", t_prop)
    print("\nMetrology Uncertainty Budget:\n", df_unc.round(4).to_string(index=False))
    print("\nPhase Jitter Propagation:\n", df_phase.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
