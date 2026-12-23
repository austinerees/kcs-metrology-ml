#!/usr/bin/env python3
"""
03_make_figures_r1.py
Reproduces the updated R1 publication figures (editable SVG + 600-DPI PNG)
addressing Reviewer #1 (Comments 3, 4, 5, 6), Reviewer #2 (Comment 1),
and Reviewer #3 (Figure 1 enlarged symbols and support-distance thresholds).
"""
import os, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(os.environ.get("KCS_OUT_DIR", "/tmp/r1_codebase/results"))
FIG_DIR = Path(os.environ.get("KCS_FIG_DIR", "/tmp/r1_codebase/figs"))
(FIG_DIR / "svg").mkdir(parents=True, exist_ok=True)
(FIG_DIR / "png").mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Cambria', 'Caladea', 'DejaVu Serif'],
    'font.size': 10, 'axes.labelsize': 10, 'axes.labelweight': 'bold',
    'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 8.5,
    'axes.linewidth': 0.8, 'legend.frameon': False,
    'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    'xtick.direction': 'out', 'ytick.direction': 'out',
})

BLUE, ORANGE, GREEN, RED, PURPLE, SKY, GREY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#5F6368'
TARGETS = ['drag_n', 'hull_sideforce_n', 'propeller_thrust_n', 'torque_magnitude_nm']
W = 6.5

def panel(ax, s):
    ax.text(-0.02, 1.04, f'({s})', transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')

def save(fig, name):
    fig.savefig(FIG_DIR / "svg" / f"{name}.svg", bbox_inches='tight', pad_inches=0.04)
    fig.savefig(FIG_DIR / "png" / f"{name}.png", dpi=600, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)

def make_fig1():
    """Figure 1: Enlarged math symbols + explicit support-distance thresholds (Reviewer #3)."""
    def box(ax, x, y, w, h, title, sub=None, ec=BLUE, fc='white', tc='black', fs=8.5, sub_fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', lw=1.0, ec=ec, fc=fc))
        if sub:
            ax.text(x + w / 2, y + h * 0.67, title, ha='center', va='center', fontsize=fs, fontweight='bold', color=tc)
            ax.text(x + w / 2, y + h * 0.27, sub, ha='center', va='center', fontsize=sub_fs, color=tc if tc != 'black' else '#222222')
        else:
            ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=fs, fontweight='bold', color=tc)

    def arr(ax, p, q, c=GREY):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, lw=1.0, color=c, shrinkA=0, shrinkB=0))

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    cols = [(0.005, BLUE, '#EAF2F8', '(A) Metrology, alignment\nand uncertainty budget'),
            (0.340, GREEN, '#E8F6F1', '(B) Physics-aware\nmulti-output learning'),
            (0.675, ORANGE, '#FDF3E3', '(C) Validation, indicative\nbounds & use boundary')]
    for x, c, fc, t in cols:
        ax.add_patch(FancyBboxPatch((x, 0.01), 0.32, 0.97, boxstyle='round,pad=0.0,rounding_size=0.015', lw=1.1, ec=c, fc=fc))
        ax.text(x + 0.16, 0.935, t, ha='center', va='center', fontsize=8.5, fontweight='bold', color=c, linespacing=1.05)

    bw = 0.29; x0 = [0.02, 0.355, 0.69]
    # Column A
    for i, (n, s) in enumerate([('IMU', 'motions'), ('Lasso', 'shaft/rud.'), ('NI', 'hull loads')]):
        box(ax, 0.02 + i * 0.1, 0.77, 0.09, 0.10, n, s, ec=BLUE, fs=8.0, sub_fs=7.2)
        arr(ax, (0.065 + i * 0.1, 0.77), (0.065 + i * 0.1, 0.735))
    steps_a = [
        ('Stable-event detection', r'native clocks + Type A/B $u_c$'),
        ('Distance coordinate', r'$s_a(t)\rightarrow\xi_a\in[0,1]$'),
        ('Equal-distance plateaux', '8% trim, quality & rudder audit'),
        ('Advance-ratio screen', r'$T/|Q|=K_T(J)/(K_Q(J)D_p)$'),
    ]
    ys_a = [0.625, 0.475, 0.325, 0.175]
    for (t, s), y in zip(steps_a, ys_a):
        box(ax, x0[0], y, bw, 0.105, t, s, ec=BLUE, fs=8.0, sub_fs=7.4)
    for y1, y2 in zip(ys_a[:-1], ys_a[1:]):
        arr(ax, (x0[0] + bw / 2, y1), (x0[0] + bw / 2, y2 + 0.105))
    box(ax, x0[0], 0.03, bw, 0.10, '171 plateaux, 43 runs', '40 condition groups', ec=BLUE, fc=BLUE, tc='white', fs=8.3, sub_fs=8.0)
    arr(ax, (x0[0] + bw / 2, 0.175), (x0[0] + bw / 2, 0.13))

    # Column B
    steps_b = [
        ('Physics-aware inputs', r'$\beta,\ \delta,\ N^*,\ \kappa,\ \epsilon_w,\ \Omega_e$ + states'),
        ('Independent targets', r'$D,\ Y_H,\ T,\ |Q|$ (+ $F_{x,R}, F_{y,R}$)'),
        ('Tree & GP learners', 'MO-ExtraTrees | LR-MTGP (ARD)'),
        ('Baselines & soft-loss', 'Physics-Param. | Ridge | kNN | PIELM'),
    ]
    ys_b = [0.75, 0.595, 0.44, 0.285]
    for (t, s), y in zip(steps_b, ys_b):
        box(ax, x0[1], y, bw, 0.11, t, s, ec=GREEN, fc='white', fs=8.0, sub_fs=7.2)
    for y1, y2 in zip(ys_b[:-1], ys_b[1:]):
        arr(ax, (x0[1] + bw / 2, y1), (x0[1] + bw / 2, y2 + 0.11))
    box(ax, x0[1], 0.08, bw, 0.135, 'Exact power projection', r'$\hat{P}=(2\pi n_{\mathrm{rpm}}/60)\max(\hat{Q},0)$', ec=GREEN, fc=GREEN, tc='white', fs=8.0, sub_fs=7.5)
    arr(ax, (x0[1] + bw / 2, 0.285), (x0[1] + bw / 2, 0.215))
    arr(ax, (x0[0] + bw, 0.08), (x0[1], 0.14), c=BLUE)

    # Column C
    steps_c = [
        ('Nested grouped CV', r'$3\times 5$ outer folds + bootstrap'),
        ('Structured holdouts', 'leeway | propulsion | wave state'),
        ('Indicative group intervals', '40 rotations (20 tr | 19 cal | 1 te)'),
        ('Support-distance classes', 'validated ($\leq P_{90}$) | elevated ($P_{90}$–$P_{97.5}$)\nno-use ($>P_{97.5}$ of $d_{\\mathrm{OOD}}$)'),
    ]
    ys_c = [0.75, 0.595, 0.44, 0.26]
    hs_c = [0.11, 0.11, 0.11, 0.135]
    for (t, s), y, h in zip(steps_c, ys_c, hs_c):
        box(ax, x0[2], y, bw, h, t, s, ec=ORANGE, fs=8.0, sub_fs=6.8 if 'validated' in s else 7.3)
    for (y1, y2, h2) in [(0.75, 0.595, 0.11), (0.595, 0.44, 0.11), (0.44, 0.26, 0.135)]:
        arr(ax, (x0[2] + bw / 2, y1), (x0[2] + bw / 2, y2 + h2))
    box(ax, x0[2], 0.08, bw, 0.125, 'Campaign-specific output', 'loads, indicative bounds, use label', ec=ORANGE, fc=ORANGE, tc='white', fs=8.0, sub_fs=7.2)
    arr(ax, (x0[2] + bw / 2, 0.26), (x0[2] + bw / 2, 0.205))
    arr(ax, (x0[1] + bw, 0.14), (x0[2], 0.14), c=GREEN)

    save(fig, "Figure_01_framework")

def make_fig5():
    """Figure 5: (a) Thrust vs torque with 3x/2.5x-4.0x invariant screen; (b) Like-for-like 34-group comparison."""
    df = pd.read_csv(OUT_DIR / "r1_plateaux_171.csv")
    lfl = pd.read_csv(OUT_DIR / "r1_thrust_like_for_like_34groups.csv")
    ref = 82.31268983250713
    flag_runs = [5, 6, 7, 33, 37, 45]

    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={'width_ratios': [1.15, 1.0]})
    a = axs[0]
    cmap = {'propeller_off': GREY, 'pot_300': SKY, 'pot_400': GREEN, 'pot_550': BLUE}
    for s, c in cmap.items():
        m = df.rpm_state == s
        a.scatter(df.torque_magnitude_nm[m], df.propeller_thrust_n[m], s=14, color=c, alpha=0.85,
                  label=s.replace('propeller_off', 'off').replace('pot_', 'pot-'))
    fl = df.run.isin(flag_runs)
    a.scatter(df.torque_magnitude_nm[fl], df.propeller_thrust_n[fl], s=48, facecolor='none', edgecolor=RED, lw=1.1,
              label='flagged (2.5–4.0×)')
    q = np.linspace(0, 0.72, 50)
    a.plot(q, ref * q, '--', color=GREY, lw=1.0)
    a.text(0.24, 15, r'ref. $T/|Q|=82.3$ m$^{-1}$', fontsize=8.5, color=GREY)
    a.annotate('Runs 5–7,33 ($J>16$)\n& 37,45 ($|Q|\\leq 0.015$)', xy=(0.06, 42), xytext=(0.14, 58),
               fontsize=7.5, color=RED, arrowprops=dict(arrowstyle='->', color=RED, lw=0.8))
    a.set_xlabel('Torque magnitude |Q| (N m)'); a.set_ylabel('Thrust T (N)')
    a.legend(ncol=1, fontsize=7.8, loc='lower right', handletextpad=0.2, framealpha=0.85, borderaxespad=0.2)
    panel(a, 'a')

    a = axs[1]
    x = np.arange(4)
    s_all = lfl[lfl.case == 'trained_40_eval_34_clean'].set_index('target').loc[TARGETS]
    s_cln = lfl[lfl.case == 'trained_34_eval_34_clean'].set_index('target').loc[TARGETS]
    a.bar(x - 0.19, s_all.r2, 0.38, color=BLUE, label='Trained 40 groups')
    a.bar(x + 0.19, s_cln.r2, 0.38, color=ORANGE, label='Trained 34 clean')
    for i in range(4):
        a.text(i - 0.19, s_all.r2.iloc[i] + 0.02, f'{s_all.r2.iloc[i]:.2f}', ha='center', fontsize=8)
        a.text(i + 0.19, s_cln.r2.iloc[i] + 0.02, f'{s_cln.r2.iloc[i]:.2f}', ha='center', fontsize=8)
    a.set_xticks(x, ['Drag', 'Side\nforce', 'Thrust', 'Torque'])
    a.set_ylabel(r'Like-for-like 34-group $R^2$ (–)')
    a.set_ylim(0, 1.05)
    a.legend(loc='upper center', ncol=2, fontsize=7.8, bbox_to_anchor=(0.5, 1.18))
    panel(a, 'b')
    fig.tight_layout(w_pad=1.4)
    save(fig, "Figure_05_thrust_screen")

def make_fig6():
    """Figure 6: (a) Leakage; (b) All 7 models mean NRMSE; (c) Bootstrap differences vs MO-ExtraTrees."""
    df_cv = pd.read_csv(OUT_DIR / "r1_grouped_cv_all_models.csv")
    df_boot = pd.read_csv(OUT_DIR / "r1_bootstrap_diffs.csv")
    import json
    summ = json.loads((OUT_DIR / "r1_modeling_summary.json").read_text())

    fig, axs = plt.subplots(1, 3, figsize=(W, 2.8), gridspec_kw={'width_ratios': [0.7, 1.45, 1.25]})
    # Panel a: leakage
    a = axs[0]
    vals = [summ['random_row_nrmse'], summ['grouped_nrmse']]
    a.bar([0, 1], vals, color=[RED, BLUE], width=0.58)
    a.set_xticks([0, 1], ['Random\nrows', 'Grouped\nCV'])
    for i, v in enumerate(vals):
        a.text(i, v + 0.015, f'{v:.3f}', ha='center', fontsize=8.5)
    a.set_ylabel('Mean NRMSE (–)'); a.set_ylim(0, 0.65); panel(a, 'a')

    # Panel b: All 7 models mean NRMSE
    a = axs[1]
    order = ['Physics-Parametric', 'Ridge', 'PIELM (expanded)', 'MO-ExtraTrees', 'LR-MTGP (expanded)', 'kNN', 'Training-Mean']
    short = ['Physics-\nParam.', 'Ridge', 'PIELM\n(exp.)', 'MO-Extra\nTrees', 'LR-MTGP\n(exp.)', 'kNN', 'Train\nMean']
    means = [df_cv[df_cv.model == m].nrmse.mean() for m in order]
    colors = [GREEN, SKY, ORANGE, BLUE, PURPLE, GREY, RED]
    y_pos = np.arange(len(order))
    a.barh(y_pos, means, color=colors, height=0.68)
    a.set_yticks(y_pos, short, fontsize=8)
    a.invert_yaxis()
    for i, v in enumerate(means):
        a.text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=8)
    a.set_xlabel('Grouped mean NRMSE (–)'); a.set_xlim(0, 1.25); panel(a, 'b')

    # Panel c: Bootstrap diffs vs MO-ExtraTrees (exclude Training-Mean to keep scale legible)
    a = axs[2]
    bsub = df_boot[df_boot.comparison != 'Training-Mean - MO-ExtraTrees'].reset_index(drop=True)
    b_labs = ['LR-MTGP\n(exp.)', 'PIELM\n(exp.)', 'Ridge', 'kNN', 'Physics-\nParam.']
    b_cols = [PURPLE, ORANGE, SKY, GREY, GREEN]
    for k, row in bsub.iterrows():
        a.errorbar(row.estimate, k, xerr=[[row.estimate - row.ci_lower_95], [row.ci_upper_95 - row.estimate]],
                   fmt='o', color=b_cols[k], capsize=3.5, ms=5)
    a.axvline(0, color=GREY, ls='--', lw=0.9)
    a.set_yticks(range(len(bsub)), b_labs, fontsize=8)
    a.invert_yaxis()
    a.set_xlabel(r'$\Delta$ NRMSE vs. Tree (–)')
    a.set_xlim(-0.18, 0.25)
    panel(a, 'c')

    fig.tight_layout(w_pad=1.0)
    save(fig, "Figure_06_grouped_performance")

def main():
    make_fig1()
    make_fig5()
    make_fig6()
    # Copy unchanged original 600-DPI PNGs so the full figure set is in one folder
    orig_dir = Path("/tmp/work/Figures_PNG_600dpi")
    if orig_dir.exists():
        for f in orig_dir.glob("*.png"):
            if f.name not in ("Figure_01_framework.png", "Figure_05_thrust_screen.png", "Figure_06_grouped_performance.png"):
                shutil.copy2(f, FIG_DIR / "png" / f.name)
    print("Generated updated R1 figures:", sorted(p.name for p in (FIG_DIR / "png").glob("*.png")))

if __name__ == "__main__":
    main()
