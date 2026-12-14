import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from run_bc_prl import empirical_bayes_shrinkage_offset, predrilling_gsi_w_and_budget, generate_multi_domain_rock_data


def test_bc_prl():
    res = np.array([0.4])
    eb = empirical_bayes_shrinkage_offset(res)
    assert 0.0 < eb < 0.4, "EB shrinkage must damp noisy k=1 offset"
    df = generate_multi_domain_rock_data(seed=7)
    s = df[df["Domain"] != "Target_Unseen"]["Vp"].values
    t = df[df["Domain"] == "Target_Unseen"]["Vp"].values
    gsi_w, k_star = predrilling_gsi_w_and_budget(s, t)
    assert 0.0 < gsi_w <= 1.0 and k_star >= 1


if __name__ == "__main__":
    test_bc_prl()
    print("PASS: rock-ucs-bayes-calibrated-transfer")
