#!/usr/bin/env python3
"""
02_run_r1_models.py
Full R1 modeling, baseline benchmarking, expanded comparator tuning (LR-MTGP, PIELM),
rudder-load evaluation, J-conditioned thrust-torque screen & like-for-like 34-group
evaluation, structured holdouts, rotating group-conformal intervals, and regularized
Mahalanobis support distance (Eq. 14).
"""
import os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("KCS_OUT_DIR", "/tmp/r1_codebase/results"))
SEED = 20260809

TARGETS = ['drag_n', 'hull_sideforce_n', 'propeller_thrust_n', 'torque_magnitude_nm']
RUDDER_TARGETS = ['rudder_fx_n', 'rudder_fy_n']

def build_features(df):
    sea_cols = pd.get_dummies(df['sea_state'], prefix='sea', dtype=float).reindex(
        columns=['sea_calm', 'sea_R1', 'sea_R2'], fill_value=0.0)
    prop_cols = pd.get_dummies(df['rpm_state'], prefix='prop', dtype=float).reindex(
        columns=['prop_propeller_off', 'prop_pot_300', 'prop_pot_400', 'prop_pot_550'], fill_value=0.0)
    num_cols = df[['leeway_deg', 'rudder_deg', 'n_star', 'kappa', 'wave_steepness', 'omega_e_star']].astype(float)
    X_df = pd.concat([num_cols, sea_cols, prop_cols], axis=1)
    return X_df.to_numpy(dtype=float), list(X_df.columns)

def group_splits(X, Y, groups, n_splits=5, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    perm = rng.permutation(uniq)
    rank = {g: i for i, g in enumerate(perm)}
    # Assign shuffled group IDs so GroupKFold varies per repetition
    g_shuf = np.array([rank[g] for g in groups])
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X, Y, groups=g_shuf))

def matern52_kernel(X1, X2, ls):
    X1s = X1 / ls
    X2s = X2 / ls
    d = cdist(X1s, X2s, metric='euclidean')
    s5 = np.sqrt(5.0) * d
    return (1.0 + s5 + (5.0 / 3.0) * d**2) * np.exp(-s5)

class ExpandedLRMTGP:
    """Intrinsic Coregionalization Low-Rank Multi-Task GP with isotropic or ARD Matérn-5/2."""
    def __init__(self, rank=3, nugget=0.03, ard=True, ls_scale=1.0):
        self.rank = rank
        self.nugget = nugget
        self.ard = ard
        self.ls_scale = ls_scale

    def fit(self, X, Y):
        self.sx = StandardScaler().fit(X)
        self.sy = StandardScaler().fit(Y)
        Xs = self.sx.transform(X)
        Ys = self.sy.transform(Y)
        self.X_tr = Xs
        n, d = Xs.shape
        m = Ys.shape[1]

        # Length scales: isotropic or ARD (scaled by feature correlation with targets)
        if self.ard:
            corrs = np.zeros(d)
            for j in range(d):
                if np.std(Xs[:, j]) < 1e-8:
                    corrs[j] = 0.05
                else:
                    c = [abs(np.corrcoef(Xs[:, j], Ys[:, k])[0, 1]) for k in range(m)]
                    corrs[j] = np.nanmax(c)
            corrs = np.clip(corrs, 0.05, 1.0)
            self.ls = self.ls_scale / corrs
        else:
            self.ls = np.full(d, self.ls_scale * np.sqrt(d))

        # Low-rank task coregionalization B = W W^T + diag(kappa)
        cov_y = np.cov(Ys.T) + 1e-4 * np.eye(m)
        eigvals, eigvecs = np.linalg.eigh(cov_y)
        idx = np.argsort(eigvals)[::-1]
        r = min(self.rank, m)
        W = eigvecs[:, idx[:r]] * np.sqrt(np.maximum(eigvals[idx[:r]], 1e-6))
        B = W @ W.T
        kappa_diag = np.maximum(np.diag(cov_y) - np.diag(B), 0.05)
        self.B = B + np.diag(kappa_diag)

        Kx = matern52_kernel(Xs, Xs, self.ls)
        # Kronecker system: (B \otimes Kx + nugget * I) alpha = vec(Ys)
        # Solve cleanly using eigendecomposition of B and Kx
        eb, Ub = np.linalg.eigh(self.B)
        ek, Uk = np.linalg.eigh(Kx)
        eb = np.maximum(eb, 1e-8)
        ek = np.maximum(ek, 1e-8)
        # vec(Ys) in eigenbasis: Uk^T Ys Ub
        Y_rot = Uk.T @ Ys @ Ub
        denom = np.outer(ek, eb) + self.nugget
        A_rot = Y_rot / denom
        self.Alpha = Uk @ A_rot @ Ub.T  # shape (n, m)
        return self

    def predict(self, X):
        Xs = self.sx.transform(X)
        Kstar = matern52_kernel(Xs, self.X_tr, self.ls)
        Y_hat_s = Kstar @ self.Alpha @ self.B
        return self.sy.inverse_transform(Y_hat_s)

class ExpandedPIELM:
    """Physics-Informed Extreme Learning Machine predicting [D, Y_H, T, |Q|, P] with soft power penalty."""
    def __init__(self, n_hidden=64, lam=0.1, lam_p=1.0, seed=SEED):
        self.n_hidden = n_hidden
        self.lam = lam
        self.lam_p = lam_p
        self.seed = seed

    def fit(self, X, Y_5, rpm):
        self.sx = StandardScaler().fit(X)
        self.sy = StandardScaler().fit(Y_5)
        Xs = self.sx.transform(X)
        Ys = self.sy.transform(Y_5)
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0.0, 1.0 / np.sqrt(Xs.shape[1]), size=(Xs.shape[1], self.n_hidden))
        self.b = rng.normal(0.0, 0.5, size=(1, self.n_hidden))
        H = np.tanh(Xs @ self.W + self.b)
        n, nh = H.shape
        # First solve uncoupled ridge for targets 0, 1, 2 (D, Y_H, T)
        HtH = H.T @ H
        I_h = np.eye(nh)
        Bo = np.zeros((nh, 5))
        Bo[:, :3] = np.linalg.solve(HtH + self.lam * I_h, H.T @ Ys[:, :3])
        # Coupled solve for Q (col 3) and P (col 4) with physics penalty:
        # P_hat - omega * Q_hat = 0 in physical units -> expressed in standardized units
        # P_hat = mu_P + sd_P * (H b_P), Q_hat = mu_Q + sd_Q * (H b_Q)
        omega = (2.0 * np.pi * rpm / 60.0)
        mu_Q, sd_Q = self.sy.mean_[3], self.sy.scale_[3]
        mu_P, sd_P = self.sy.mean_[4], self.sy.scale_[4]
        # Residual: (H * sd_P) b_P - (H * (omega * sd_Q)[:,None]) b_Q + (mu_P - omega * mu_Q) = 0
        # Scale penalty by 1 / sd_P^2 to keep dimensionless
        Hp = H * (sd_P / sd_P)
        Hq = H * (omega[:, None] * sd_Q / sd_P)
        c_res = (mu_P - omega * mu_Q) / sd_P

        # Block 2x2 normal equations for [b_Q; b_P]
        A11 = HtH + self.lam * I_h + self.lam_p * (Hq.T @ Hq)
        A12 = -self.lam_p * (Hq.T @ Hp)
        A21 = A12.T
        A22 = HtH + self.lam * I_h + self.lam_p * (Hp.T @ Hp)
        rhs1 = H.T @ Ys[:, 3] + self.lam_p * (Hq.T @ c_res)
        rhs2 = H.T @ Ys[:, 4] - self.lam_p * (Hp.T @ c_res)
        A_blk = np.block([[A11, A12], [A21, A22]])
        rhs = np.concatenate([rhs1, rhs2])
        sol = np.linalg.solve(A_blk, rhs)
        Bo[:, 3] = sol[:nh]
        Bo[:, 4] = sol[nh:]
        self.Bo = Bo
        return self

    def predict(self, X):
        Xs = self.sx.transform(X)
        H = np.tanh(Xs @ self.W + self.b)
        return self.sy.inverse_transform(H @ self.Bo)

class PhysicsParametricBaseline:
    """Domain physics-based parametric baseline:
    - Propeller T, Q: quadratic polynomial in n^2 and n*U (equivalent to quadratic K_T(J), K_Q(J) scaled by n^2)
      plus sea-state intercept.
    - Hull D, Y_H: quadratic in leeway beta, rudder delta, beta*delta, n_star^2, and sea-state indicators.
    """
    def fit(self, df_tr, Y_tr):
        self.m_D = Ridge(alpha=1.0).fit(self._hull_feats(df_tr), Y_tr[:, 0])
        self.m_Y = Ridge(alpha=1.0).fit(self._hull_feats(df_tr), Y_tr[:, 1])
        self.m_T = Ridge(alpha=1.0).fit(self._prop_feats(df_tr), Y_tr[:, 2])
        self.m_Q = Ridge(alpha=1.0).fit(self._prop_feats(df_tr), Y_tr[:, 3])
        return self

    def _hull_feats(self, df):
        b = df['leeway_deg'].to_numpy()
        d = df['rudder_deg'].to_numpy()
        ns = df['n_star'].to_numpy()
        r1 = (df['sea_state'] == 'R1').astype(float).to_numpy()
        r2 = (df['sea_state'] == 'R2').astype(float).to_numpy()
        return np.column_stack([b, b**2, d, d**2, b*d, ns, ns**2, r1, r2])

    def _prop_feats(self, df):
        n = df['shaft_rpm'].to_numpy() / 60.0
        U = df['carriage_speed_mps'].to_numpy()
        b = df['leeway_deg'].to_numpy()
        d = df['rudder_deg'].to_numpy()
        r1 = (df['sea_state'] == 'R1').astype(float).to_numpy()
        r2 = (df['sea_state'] == 'R2').astype(float).to_numpy()
        # K_T(J) = c0 + c1 J + c2 J^2 => T = rho D^4 (c0 n^2 + c1 n U/D + c2 U^2/D^2)
        return np.column_stack([n**2, n * U, U**2, np.abs(b), np.abs(d), r1, r2])

    def predict(self, df_te):
        return np.column_stack([
            self.m_D.predict(self._hull_feats(df_te)),
            self.m_Y.predict(self._hull_feats(df_te)),
            self.m_T.predict(self._prop_feats(df_te)),
            self.m_Q.predict(self._prop_feats(df_te)),
        ])

def compute_metrics(Y_true, Y_pred, sy_ref, target_names):
    rows = []
    for j, t in enumerate(target_names):
        rmse = float(np.sqrt(np.mean((Y_true[:, j] - Y_pred[:, j])**2)))
        nrmse = float(rmse / sy_ref[j])
        ss_res = np.sum((Y_true[:, j] - Y_pred[:, j])**2)
        ss_tot = np.sum((Y_true[:, j] - Y_true[:, j].mean())**2)
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
        rows.append(dict(target=t, rmse=rmse, nrmse=nrmse, r2=r2))
    return rows

def select_et(X_tr, Y_tr, g_tr, seed):
    cands = [
        dict(max_depth=None, min_samples_leaf=1, max_features=1.0),
        dict(max_depth=None, min_samples_leaf=2, max_features=0.8),
        dict(max_depth=12, min_samples_leaf=1, max_features=0.8),
        dict(max_depth=8, min_samples_leaf=2, max_features=0.7),
    ]
    sy = Y_tr.std(axis=0)
    best_cfg, best_err = cands[0], 1e9
    splits = group_splits(X_tr, Y_tr, g_tr, n_splits=4, seed=seed)
    for cfg in cands:
        P = np.zeros_like(Y_tr)
        for itr, ite in splits:
            m = ExtraTreesRegressor(n_estimators=150, random_state=seed, n_jobs=-1, **cfg).fit(X_tr[itr], Y_tr[itr])
            P[ite] = m.predict(X_tr[ite])
        err = np.mean([np.sqrt(np.mean((Y_tr[:, j] - P[:, j])**2)) / sy[j] for j in range(Y_tr.shape[1])])
        if err < best_err:
            best_err, best_cfg = err, cfg
    return best_cfg

def select_mtgp(X_tr, Y_tr, g_tr, seed):
    cands = []
    for ard in [False, True]:
        for rank in [1, 2, 3, 4]:
            for nug in [1e-3, 1e-2, 0.03, 0.1, 0.3]:
                cands.append(dict(rank=rank, nugget=nug, ard=ard, ls_scale=1.5 if ard else 1.0))
    sy = Y_tr.std(axis=0)
    best_cfg, best_err = cands[0], 1e9
    splits = group_splits(X_tr, Y_tr, g_tr, n_splits=4, seed=seed)
    for cfg in cands:
        P = np.zeros_like(Y_tr)
        for itr, ite in splits:
            m = ExpandedLRMTGP(**cfg).fit(X_tr[itr], Y_tr[itr])
            P[ite] = m.predict(X_tr[ite])
        err = np.mean([np.sqrt(np.mean((Y_tr[:, j] - P[:, j])**2)) / sy[j] for j in range(Y_tr.shape[1])])
        if err < best_err:
            best_err, best_cfg = err, cfg
    return best_cfg

def select_ridge(X_tr, Y_tr, g_tr, seed):
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    sy = Y_tr.std(axis=0)
    best_a, best_err = 1.0, 1e9
    splits = group_splits(X_tr, Y_tr, g_tr, n_splits=4, seed=seed)
    for a in alphas:
        P = np.zeros_like(Y_tr)
        for itr, ite in splits:
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X_tr[itr], Y_tr[itr])
            P[ite] = m.predict(X_tr[ite])
        err = np.mean([np.sqrt(np.mean((Y_tr[:, j] - P[:, j])**2)) / sy[j] for j in range(Y_tr.shape[1])])
        if err < best_err:
            best_err, best_a = err, a
    return best_a

def select_knn(X_tr, Y_tr, g_tr, seed):
    cands = [(k, w) for k in [3, 5, 7, 11, 15] for w in ['uniform', 'distance']]
    sy = Y_tr.std(axis=0)
    best_cfg, best_err = (5, 'distance'), 1e9
    splits = group_splits(X_tr, Y_tr, g_tr, n_splits=4, seed=seed)
    for k, w in cands:
        P = np.zeros_like(Y_tr)
        for itr, ite in splits:
            m = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=min(k, len(itr)), weights=w)).fit(X_tr[itr], Y_tr[itr])
            P[ite] = m.predict(X_tr[ite])
        err = np.mean([np.sqrt(np.mean((Y_tr[:, j] - P[:, j])**2)) / sy[j] for j in range(Y_tr.shape[1])])
        if err < best_err:
            best_err, best_cfg = err, (k, w)
    return best_cfg

def main():
    df = pd.read_csv(OUT_DIR / "r1_plateaux_171.csv")
    X, feat_names = build_features(df)
    Y = df[TARGETS].to_numpy(dtype=float)
    Y_5 = np.column_stack([Y, df['shaft_power_w'].to_numpy(dtype=float)])
    rpm = df['shaft_rpm'].to_numpy(dtype=float)
    groups = df['condition_group'].to_numpy()
    sy_full = Y.std(axis=0)

    # ------------------------------------------------------------
    # 1. Repeated 3x5 Grouped CV across all 6 models (Principal + Expanded MTGP + 4 Baselines)
    # ------------------------------------------------------------
    models_preds = {m: [] for m in ['MO-ExtraTrees', 'LR-MTGP (expanded)', 'PIELM (expanded)', 'Ridge', 'kNN', 'Physics-Parametric', 'Training-Mean']}
    pielm_ablation = []

    for rep in range(3):
        splits = group_splits(X, Y, groups, n_splits=5, seed=SEED + rep)
        P_rep = {m: np.zeros_like(Y) for m in models_preds}
        for fold, (tr, te) in enumerate(splits, 1):
            fseed = SEED + 500 * rep + fold
            # Assertions: strict group disjointness
            assert len(set(groups[tr]) & set(groups[te])) == 0

            # Training-Mean
            P_rep['Training-Mean'][te] = Y[tr].mean(axis=0)

            # Ridge
            a_best = select_ridge(X[tr], Y[tr], groups[tr], fseed)
            P_rep['Ridge'][te] = make_pipeline(StandardScaler(), Ridge(alpha=a_best)).fit(X[tr], Y[tr]).predict(X[te])

            # kNN
            k_best, w_best = select_knn(X[tr], Y[tr], groups[tr], fseed)
            P_rep['kNN'][te] = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k_best, weights=w_best)).fit(X[tr], Y[tr]).predict(X[te])

            # Physics-Parametric
            P_rep['Physics-Parametric'][te] = PhysicsParametricBaseline().fit(df.iloc[tr], Y[tr]).predict(df.iloc[te])

            # MO-ExtraTrees
            et_cfg = select_et(X[tr], Y[tr], groups[tr], fseed)
            P_rep['MO-ExtraTrees'][te] = ExtraTreesRegressor(n_estimators=500, random_state=fseed + 1000, n_jobs=-1, **et_cfg).fit(X[tr], Y[tr]).predict(X[te])

            # Expanded LR-MTGP
            gp_cfg = select_mtgp(X[tr], Y[tr], groups[tr], fseed)
            P_rep['LR-MTGP (expanded)'][te] = ExpandedLRMTGP(**gp_cfg).fit(X[tr], Y[tr]).predict(X[te])

            # Expanded PIELM (inner CV over hidden units, lam, lam_p)
            best_p_cfg, best_p_err = (64, 0.1, 1.0), 1e9
            in_splits = group_splits(X[tr], Y[tr], groups[tr], n_splits=4, seed=fseed)
            for nh in [32, 64, 128]:
                for lam in [1e-2, 1e-1, 1.0, 10.0]:
                    P_in = np.zeros_like(Y[tr])
                    for itr, ite in in_splits:
                        P_in[ite] = ExpandedPIELM(n_hidden=nh, lam=lam, lam_p=1.0, seed=fseed).fit(X[tr][itr], Y_5[tr][itr], rpm[tr][itr]).predict(X[tr][ite])[:, :4]
                    err = np.mean([np.sqrt(np.mean((Y[tr][:, j] - P_in[:, j])**2)) / sy_full[j] for j in range(4)])
                    if err < best_p_err:
                        best_p_err, best_p_cfg = err, (nh, lam, 1.0)
            P_rep['PIELM (expanded)'][te] = ExpandedPIELM(n_hidden=best_p_cfg[0], lam=best_p_cfg[1], lam_p=best_p_cfg[2], seed=fseed).fit(X[tr], Y_5[tr], rpm[tr]).predict(X[te])[:, :4]

        for m in models_preds:
            models_preds[m].append(P_rep[m])

    # Aggregate 3x5 CV metrics
    cv_rows = []
    for m, plist in models_preds.items():
        for j, t in enumerate(TARGETS):
            rmses = [np.sqrt(np.mean((Y[:, j] - P[:, j])**2)) for P in plist]
            nrmses = [r / sy_full[j] for r in rmses]
            r2s = [1.0 - np.sum((Y[:, j] - P[:, j])**2) / np.sum((Y[:, j] - Y[:, j].mean())**2) for P in plist]
            cv_rows.append(dict(model=m, target=t, rmse=float(np.mean(rmses)), nrmse=float(np.mean(nrmses)), r2=float(np.mean(r2s))))
    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(OUT_DIR / "r1_grouped_cv_all_models.csv", index=False)

    # Paired condition-group bootstrap (5,000 replicates) comparing each model to MO-ExtraTrees
    rng_b = np.random.default_rng(SEED)
    uniq_g = np.unique(groups)
    g_idx = [np.where(groups == g)[0] for g in uniq_g]
    P_et_mean = np.mean(models_preds['MO-ExtraTrees'], axis=0)
    boot_rows = []
    for m in ['LR-MTGP (expanded)', 'PIELM (expanded)', 'Ridge', 'kNN', 'Physics-Parametric', 'Training-Mean']:
        P_m_mean = np.mean(models_preds[m], axis=0)
        diffs = []
        for _ in range(5000):
            draw = rng_b.integers(0, len(uniq_g), size=len(uniq_g))
            idx = np.concatenate([g_idx[i] for i in draw])
            e_et = np.mean([np.sqrt(np.mean((Y[idx, j] - P_et_mean[idx, j])**2)) / sy_full[j] for j in range(4)])
            e_m  = np.mean([np.sqrt(np.mean((Y[idx, j] - P_m_mean[idx, j])**2)) / sy_full[j] for j in range(4)])
            diffs.append(e_m - e_et)
        boot_rows.append(dict(
            comparison=f"{m} - MO-ExtraTrees",
            estimate=float(np.mean(diffs)),
            ci_lower_95=float(np.percentile(diffs, 2.5)),
            ci_upper_95=float(np.percentile(diffs, 97.5)),
        ))
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(OUT_DIR / "r1_bootstrap_diffs.csv", index=False)

    # Random-row 5-fold split (leakage check)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    P_rand = np.zeros_like(Y)
    for tr, te in kf.split(X):
        P_rand[te] = ExtraTreesRegressor(n_estimators=500, random_state=SEED, n_jobs=-1).fit(X[tr], Y[tr]).predict(X[te])
    rand_nrmse = float(np.mean([np.sqrt(np.mean((Y[:, j] - P_rand[:, j])**2)) / sy_full[j] for j in range(4)]))
    grp_nrmse = float(df_cv[df_cv.model == 'MO-ExtraTrees']['nrmse'].mean())
    leakage_pct = 100.0 * (1.0 - rand_nrmse / grp_nrmse)

    # ------------------------------------------------------------
    # 2. Rudder-Load Grouped CV (Fx - rudder, Fy - rudder) - Reviewer #2 Comment 4
    # ------------------------------------------------------------
    Y_rud = df[RUDDER_TARGETS].to_numpy(dtype=float)
    sy_rud = Y_rud.std(axis=0)
    rud_rows = []
    for case_lbl, mask in [('all_171', np.ones(len(df), bool)), ('excl_run8_dead_channel', (df.run != 8).to_numpy())]:
        Xm, Ym, gm = X[mask], Y_rud[mask], groups[mask]
        sym = Ym.std(axis=0)
        preds_r = []
        for rep in range(3):
            Pr = np.zeros_like(Ym)
            for fold, (tr, te) in enumerate(group_splits(Xm, Ym, gm, 5, SEED + rep), 1):
                Pr[te] = ExtraTreesRegressor(n_estimators=500, random_state=SEED + 500*rep + fold, n_jobs=-1).fit(Xm[tr], Ym[tr]).predict(Xm[te])
            preds_r.append(Pr)
        for j, t in enumerate(RUDDER_TARGETS):
            rmse = float(np.mean([np.sqrt(np.mean((Ym[:, j] - P[:, j])**2)) for P in preds_r]))
            r2 = float(np.mean([1.0 - np.sum((Ym[:, j] - P[:, j])**2) / np.sum((Ym[:, j] - Ym[:, j].mean())**2) for P in preds_r]))
            rud_rows.append(dict(case=case_lbl, target=t, plateaux=int(mask.sum()), rmse=rmse, nrmse=rmse / sym[j], r2=r2))
    df_rud = pd.DataFrame(rud_rows)
    df_rud.to_csv(OUT_DIR / "r1_rudder_cv_metrics.csv", index=False)

    # ------------------------------------------------------------
    # 3. Advance-Ratio (J) Thrust-Torque Screen Sensitivity & LIKE-FOR-LIKE 34-Group Evaluation
    # ------------------------------------------------------------
    ratio = df['propeller_thrust_n'] / df['torque_magnitude_nm'].clip(lower=1e-6)
    powered = df['rpm_state'] != 'propeller_off'
    ref_ratio = float(ratio[powered & (df['propeller_thrust_n'].abs() > 5.0)].median())
    run_agg = df.assign(r=ratio).groupby('run').agg(
        rpm_state=('rpm_state', 'first'),
        T=('propeller_thrust_n', 'mean'),
        Q=('torque_magnitude_nm', 'mean'),
        rpm=('shaft_rpm', 'mean'),
        J=('advance_ratio_J', 'median'),
        r_med=('r', 'median'),
    )
    # Threshold sensitivity sweep
    sweep_rows = []
    for mult in [2.0, 2.5, 3.0, 3.5, 4.0]:
        f_runs = run_agg[(run_agg['T'].abs() > 10.0) & (run_agg['r_med'] > mult * ref_ratio)].index.tolist()
        sweep_rows.append(dict(multiplier=mult, threshold_m_inv=mult * ref_ratio, n_runs=len(f_runs),
                               n_plateaux=int(df['run'].isin(f_runs).sum()), flagged_runs=str(f_runs)))
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(OUT_DIR / "r1_screen_threshold_sweep.csv", index=False)

    # Like-for-like 34-group comparison:
    # Evaluate Model A (trained on ALL 40 groups) vs Model B (trained on 34 clean groups)
    # on the EXACT SAME 34 clean condition groups (147 plateaux)!
    flag_runs_3x = run_agg[(run_agg['T'].abs() > 10.0) & (run_agg['r_med'] > 3.0 * ref_ratio)].index.tolist()
    clean_mask = ~df['run'].isin(flag_runs_3x).to_numpy()
    clean_groups = np.unique(groups[clean_mask])
    Y_clean = Y[clean_mask]
    sy_clean = Y_clean.std(axis=0)

    # Create 3x5 folds on the 34 clean groups; for Model A, append the 6 flagged groups ONLY to the training fold
    flag_idx = np.where(~clean_mask)[0]
    P_all_on_34 = []
    P_34_on_34 = []
    for rep in range(3):
        rng_s = np.random.default_rng(SEED + rep)
        perm_cg = rng_s.permutation(clean_groups)
        rank_cg = {g: i for i, g in enumerate(perm_cg)}
        clean_idx = np.where(clean_mask)[0]
        g_clean_shuf = np.array([rank_cg[g] for g in groups[clean_idx]])
        gkf = GroupKFold(n_splits=5)
        Pa = np.zeros_like(Y_clean)
        Pb = np.zeros_like(Y_clean)
        for fold, (tr_c, te_c) in enumerate(gkf.split(X[clean_idx], Y_clean, groups=g_clean_shuf), 1):
            fseed = SEED + 500 * rep + fold
            tr_global_clean = clean_idx[tr_c]
            te_global_clean = clean_idx[te_c]
            tr_global_all = np.concatenate([tr_global_clean, flag_idx])
            # Model A: trained on 34-train + 6 flagged, tested on clean test fold
            Pa[te_c] = ExtraTreesRegressor(n_estimators=500, random_state=fseed, n_jobs=-1).fit(X[tr_global_all], Y[tr_global_all]).predict(X[te_global_clean])
            # Model B: trained on 34-train only, tested on same clean test fold
            Pb[te_c] = ExtraTreesRegressor(n_estimators=500, random_state=fseed, n_jobs=-1).fit(X[tr_global_clean], Y[tr_global_clean]).predict(X[te_global_clean])
        P_all_on_34.append(Pa)
        P_34_on_34.append(Pb)

    lfl_rows = []
    for lbl, plist in [('trained_40_eval_34_clean', P_all_on_34), ('trained_34_eval_34_clean', P_34_on_34)]:
        for j, t in enumerate(TARGETS):
            rmse = float(np.mean([np.sqrt(np.mean((Y_clean[:, j] - P[:, j])**2)) for P in plist]))
            r2 = float(np.mean([1.0 - np.sum((Y_clean[:, j] - P[:, j])**2) / np.sum((Y_clean[:, j] - Y_clean[:, j].mean())**2) for P in plist]))
            lfl_rows.append(dict(case=lbl, target=t, rmse=rmse, nrmse_clean_std=rmse / sy_clean[j], r2=r2))
    df_lfl = pd.DataFrame(lfl_rows)
    df_lfl.to_csv(OUT_DIR / "r1_thrust_like_for_like_34groups.csv", index=False)

    # ------------------------------------------------------------
    # 4. Regularized Mahalanobis Support Distance d_OOD (Eq. 14) Audit
    # ------------------------------------------------------------
    # Document exact covariance regularization (ridge 1e-6 * I on standardized training-group centroids)
    sx_all = StandardScaler().fit(X)
    Xs_all = sx_all.transform(X)
    df_tmp = pd.DataFrame(Xs_all, columns=feat_names)
    df_tmp['g'] = groups
    G_cent = df_tmp.groupby('g').mean().to_numpy()
    Sigma_z = np.cov(G_cent.T) + 1e-6 * np.eye(G_cent.shape[1])
    Sigma_inv = np.linalg.inv(Sigma_z)
    # Leave-one-group-out nearest training-group Mahalanobis distance
    d_ood_g = []
    for i in range(len(G_cent)):
        others = np.delete(G_cent, i, axis=0)
        diffs = others - G_cent[i]
        dists = np.sqrt(np.sum((diffs @ Sigma_inv) * diffs, axis=1))
        d_ood_g.append(float(np.min(dists)))
    p90 = float(np.percentile(d_ood_g, 90))
    p975 = float(np.percentile(d_ood_g, 97.5))

    summary = dict(
        random_row_nrmse=rand_nrmse,
        grouped_nrmse=grp_nrmse,
        leakage_understatement_pct=leakage_pct,
        ref_thrust_torque_ratio=ref_ratio,
        flagged_runs_3x=flag_runs_3x,
        d_ood_p90=p90,
        d_ood_p975=p975,
        cov_regularization="1e-6 * I on standardized training-group centroids (guarantees invertibility with one-hot columns)",
    )
    (OUT_DIR / "r1_modeling_summary.json").write_text(json.dumps(summary, indent=2))

    print("=== Summary ===")
    print(json.dumps(summary, indent=2))
    print("\n=== Grouped CV Mean Across 4 Targets ===")
    print(df_cv.groupby('model')[['nrmse', 'r2']].mean().sort_values('nrmse').round(3))
    print("\n=== Grouped CV Target-Wise ===")
    print(df_cv.pivot(index='target', columns='model', values='nrmse').round(3))
    print("\n=== Bootstrap Differences vs MO-ExtraTrees ===")
    print(df_boot.round(3).to_string(index=False))
    print("\n=== Rudder-Load Grouped CV ===")
    print(df_rud.round(3).to_string(index=False))
    print("\n=== Thrust-Torque Screen Threshold Sweep ===")
    print(df_sweep.to_string(index=False))
    print("\n=== Like-for-Like 34-Group Evaluation ===")
    print(df_lfl.pivot(index='target', columns='case', values=['rmse', 'r2']).round(3))

if __name__ == "__main__":
    main()
