# Design Notes — `smart-payment-router-ml`

Core problem framing, mathematical formulation, design trade-offs, and known limitations.

## 1. Problem Framing
In global checkout, picking the highest-auth-rate PSP leaves money on the table via interchange/gateway fees, while picking the cheapest PSP tanks authorization rates and causes hidden abandonment from latency. Worse, **batch models react too slowly to sudden vendor outages**, and **chargeback labels arrive weeks after authorization**.

This system solves all four problems together:
1. **Leakage-free causal features:** Rolling auth/latency trackers (`peek` *before* `push`) so training matches serving exactly.
2. **Calibrated probabilities:** Expected-value ranking requires *well-calibrated* probabilities (ECE), not just good ranking (ROC-AUC).
3. **Multi-objective decision layer:** Decouples prediction (`P(auth)`, `P(cb)`) from business logic (`E[NetValue]`) so fee changes or latency penalties never force a full retrain.
4. **Online outage resilience:** Pairs the offline ML prior with a per-`(region, psp)` Discounted Beta-Bernoulli Thompson Sampling bandit + consecutive-failure circuit breaker.

## 2. Core Equations

### Expected Net Value
$$\mathbb{E}[\text{Net}(tx, p)] = \hat{p}_{\text{auth}} \cdot \big(A - (\beta_p A + f_p) - \hat{p}_{\text{cb}}(A + c_{\text{cb}})\big) - \lambda \cdot \frac{\text{lat}_p}{100}$$
- $A$: amount, $\beta_p$: fee bps, $f_p$: fixed fee, $\hat{p}_{\text{cb}}$: conditional `P(chargeback | authorized)`, $c_{\text{cb}}$: chargeback fee, $\lambda$: abandonment latency penalty.
- **Why separate from the ML model?** PSP contracts and risk tolerances change weekly; updating a formula constant takes seconds without retraining.

### Platt Calibration on Log-Odds
$$\hat{p}_{\text{cal}} = \sigma(a \cdot \text{logit}(\hat{p}_{\text{raw}}) + b)$$
- Fit strictly on the **validation split** (never train!), reducing LightGBM raw ECE from **0.0747 → 0.0535** on full test (**0.0150** on stationary slices).

### Doubly Robust Offline Policy Evaluation (DR-OPE)
$$\hat{V}_{\text{DR}}(\pi) = \frac{1}{N}\sum_{i=1}^{N}\Big[\hat{Q}(x_i, \pi(x_i)) + \text{clip}\Big(\frac{\mathbf{1}[a_i = \pi(x_i)]}{e(a_i \mid x_i)}, 0, M\Big)\big(r_i - \hat{Q}(x_i, a_i)\big)\Big]$$
- Combines direct model $\hat{Q}$ (low variance, biased if misspecified) with clipped IPS (low bias, high variance). Consistent if **either** the propensity model $e$ **or** reward model $\hat{Q}$ is accurate!
- **Why did our simulator log `propensity`?** Because you cannot evaluate a counterfactual routing policy unbiasedly without exploration (`epsilon = 0.25`) in the logging policy.

## 3. Design Trade-offs & Limitations

1. **Why did LogisticRegression (AUC 0.717) beat LightGBM (AUC 0.671) in your own benchmark?**
   - Our drift report caught `rolling_auth_rate_issuer_psp_24h` drifting at **PSI = 0.448** (plus the NA/EU outage). Trees make axis-aligned step splits that extrapolate poorly under covariate drift on an additive log-odds surface; L2-regularized linear weights stayed smooth. **That's why the automated promotion gate correctly returned `REJECT` instead of shipping a worse model.** In production, I'd promote the best candidate per validation LogLoss/ECE rather than locking to one model family, and re-verify on slices.
2. **Why is `match_rate = 7.85%` in DR-OPE a warning sign?**
   - Low overlap between the logging policy (`psp_alpha` 80% static) and the target EV policy (`psp_beta`/`psp_delta`) inflates IPS variance (even with clipping `M=15`). In production, you fix this with safe small-percent online randomization (or shadow/canary A/B tests) before scaling traffic.
3. **Why did you avoid `pickle` in serving?**
   - Arbitrary code execution risk on tampered artifacts and fragile cross-version compatibility. Pure JSON (`FeatureEncoder`, `PlattCalibrator`, `registry.json`) + **ONNX Runtime** gives safe deserialization, **1.6e-7 parity**, and **0.104 ms p99** CPU inference.
4. **How would you scale this to 100K+ RPS at Google Payments?**
   - Move `PointInTimeFeatureStore` into an online low-latency KV store (Spanner/Bigtable + Flink/Dataflow streaming counters), batch/export ONNX/TF Serving in C++/Go without Python GIL overhead, run multi-armed bandits with sharded atomic counters + Redis/Memcache sync, and wrap inference in a hard deadline (e.g., 15 ms) falling back to cached regional priority tables.
5. **What is the biggest weakness of this project if I ask how to improve it?**
   - The data is synthetic and single-stage (no real issuer/merchant cold-start graph embeddings, no multi-attempt retry feedback loop—that's Project 2!). Also `serve.py` currently uses static fallback rolling features instead of hooking up the live `PointInTimeFeatureStore` behind an async outcome-feedback endpoint.
