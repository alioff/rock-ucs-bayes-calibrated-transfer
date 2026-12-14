"""
Bayes-Calibrated Physics-Residual Learning (BC-PRL) for Cross-Country Rock UCS
Domain Adaptation, Non-Invasive Covariate Alignment, and Pre-Drilling Core Budgeting.
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error


def empirical_bayes_shrinkage_offset(residuals_log: np.ndarray, tau_dom: float = 0.25, sigma_res: float = 0.22) -> float:
    """
    Closed-form James-Stein / Empirical Bayes shrinkage estimator for k-shot domain shift:
        lambda_k = (k * tau^2) / (k * tau^2 + (pi / 2) * sigma^2)
    Eliminates the k=1 instability spike of unregularized median offsets.
    """
    k = len(residuals_log)
    if k == 0:
        return 0.0
    lam = (k * (tau_dom ** 2)) / (k * (tau_dom ** 2) + (np.pi / 2.0) * (sigma_res ** 2))
    return float(lam * np.median(residuals_log))


def predrilling_gsi_w_and_budget(source_vp: np.ndarray, target_vp: np.ndarray):
    """Pre-drilling Wasserstein Geological Similarity Index (GSI_W) and prescribed core budget k*."""
    s_std = (source_vp - source_vp.mean()) / max(source_vp.std(), 1e-6)
    t_std = (target_vp - source_vp.mean()) / max(source_vp.std(), 1e-6)
    w2 = float(wasserstein_distance(s_std, t_std))
    gsi_w = float(np.exp(-0.75 * w2))
    k_star = int(np.ceil(12.0 * (1.0 - gsi_w)))
    return gsi_w, max(k_star, 1)


def mode_c_griffith_prior(rho_d: np.ndarray, is50: np.ndarray) -> np.ndarray:
    """Mode C (rho_d - I_s(50)) Griffith microcrack branch for Vp-absent cores."""
    return 1.95 + 0.85 * np.log(np.maximum(rho_d, 1.0)) + 0.72 * np.log(np.maximum(is50, 0.1))


def generate_multi_domain_rock_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    domains = [
        ("Domain_A", 0.00, 4.4, 0.7),
        ("Domain_B", -0.10, 4.1, 0.8),
        ("Domain_C", 0.08, 4.8, 0.6),
        ("Target_Unseen", 0.28, 3.5, 0.9),
    ]
    rows = []
    for name, shift, vp_mu, vp_sd in domains:
        n = 75
        vp = np.clip(rng.normal(vp_mu, vp_sd, n), 1.8, 6.6)
        rho = np.clip(2.05 + 0.11 * vp + rng.normal(0, 0.12, n), 1.7, 2.95)
        is50 = np.clip(0.35 * (vp ** 1.6) + rng.normal(0, 0.9, n), 0.5, 11.5)
        log_ucs = 1.65 + 0.52 * np.log(vp) + 0.65 * np.log(rho) + 0.58 * np.log(is50) + shift + rng.normal(0, 0.20, n)
        for i in range(n):
            rows.append({"Domain": name, "Vp": vp[i], "rho_d": rho[i], "IS50": is50[i], "UCS": np.exp(log_ucs[i])})
    return pd.DataFrame(rows)


def main():
    df = generate_multi_domain_rock_data()
    src = df[df["Domain"] != "Target_Unseen"].reset_index(drop=True)
    tgt = df[df["Domain"] == "Target_Unseen"].reset_index(drop=True)

    gsi_w, k_star = predrilling_gsi_w_and_budget(src["Vp"].values, tgt["Vp"].values)
    feats = ["Vp", "rho_d", "IS50"]
    # Non-invasive covariate-shift weights from unlabeled target Vp/rho_d distribution
    mu_t = tgt[["Vp", "rho_d"]].mean().values
    sd_t = tgt[["Vp", "rho_d"]].std().values + 1e-6
    d2 = np.sum(((src[["Vp", "rho_d"]].values - mu_t) / sd_t) ** 2, axis=1)
    weights = np.exp(-0.25 * d2)

    prior_src = mode_c_griffith_prior(src["rho_d"].values, src["IS50"].values)
    prior_tgt = mode_c_griffith_prior(tgt["rho_d"].values, tgt["IS50"].values)

    gbr = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    gbr.fit(src[feats], np.log(src["UCS"].values) - prior_src, sample_weight=weights)
    raw_log_pred = prior_tgt + gbr.predict(tgt[feats])

    rng = np.random.default_rng(42)
    sel = rng.choice(len(tgt), size=k_star, replace=False)
    res_cal = np.log(tgt["UCS"].values[sel]) - raw_log_pred[sel]
    eb_shift = empirical_bayes_shrinkage_offset(res_cal)
    eb_pred = np.exp(raw_log_pred + eb_shift)
    raw_pred = np.exp(raw_log_pred)

    print(f"BC-PRL Pre-Drilling GSI_W={gsi_w:.3f} -> Prescribed k*={k_star} cores")
    print(f"Zero-Shot RMSE={root_mean_squared_error(tgt['UCS'], raw_pred):.1f} MPa -> k*-Shot EB RMSE={root_mean_squared_error(tgt['UCS'], eb_pred):.1f} MPa")


if __name__ == "__main__":
    main()
