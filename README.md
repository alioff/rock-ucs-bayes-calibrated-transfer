# BC-PRL: Bayes-Calibrated Physics-Residual Learning for Cross-Domain Rock UCS Transfer

Code-only repository implementing **BC-PRL** for cross-country and cross-formation intact rock UCS transfer, combining Empirical Bayes shrinkage calibration, non-invasive covariate alignment, and pre-drilling core-budget planning.

![BC-PRL Empirical Bayes Shrinkage & Pre-Drilling Nomogram Demo](docs/demo_figure.png)
*Synthetic demonstration: Empirical Bayes shrinkage eliminating the $k=1$ instability spike of unregularized median calibration (left) and pre-drilling Wasserstein $\text{GSI}_{\mathcal{W}}$ core-budget nomogram $k^* = \lceil 12(1 - \text{GSI}_{\mathcal{W}}) \rceil$ (right).*

## Key Capabilities
- **Empirical Bayes Shrinkage Calibration:** Closed-form James–Stein weighting $\lambda_k = \frac{k\tau^2}{k\tau^2 + (\pi/2)\sigma^2}$ prevents noisy single-core ($k=1$) overcorrection.
- **Non-Invasive Covariate Alignment:** Reweights source rock cores using unlabeled target $(V_p, \rho_d)$ distribution proximity before destructive testing.
- **Mode C Griffith Microcrack Branch:** Handles $V_p$-absent rock cohorts using $(\rho_d, I_{s(50)})$ physics priors.
- **Pre-Drilling $\text{GSI}_{\mathcal{W}}$ Nomogram:** Estimates required local calibration cores $k^*$ before drilling begins.

## Usage

```bash
pip install -r requirements.txt
python src/run_bc_prl.py
```
