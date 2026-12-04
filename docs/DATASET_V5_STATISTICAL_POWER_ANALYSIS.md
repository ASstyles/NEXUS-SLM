# Dataset V5 Statistical Power & Sample-Size Analysis

> **Status:** Complete | **Generator Script:** [`nexus/power_analysis.py`](../nexus/power_analysis.py)  
> **Machine-Readable Artifact:** [`experiments/artifacts/v5_statistical_power_analysis.json`](../experiments/artifacts/v5_statistical_power_analysis.json)  
> **Baseline Reference:** [`data/v4/dataset_v4_manifest.json`](../data/v4/dataset_v4_manifest.json) ($N_{\text{test}} = 144$)

---

## 1. Purpose & Non-Sufficiency of $N=144$ / $N=150$ Holdouts

Previously reported benchmarks on Dataset V3 ($N=150$) and Dataset V4 ($N=144$) eliminated template inflation and label conflicts, but remain **statistically underpowered** for broad generalisation claims, narrow subgroup confidence intervals, and small-to-moderate neural vs. classical model comparisons:

- **V4 Empirical Test Distribution (`data/v4/test.jsonl`, $N=144$):**
  - **Categories (14):** Support ranges from $9$ (`account_closure`, `billing`, `fraud_report`, `technical_issue` — $6.25\%$ each) to $13$ (`payment_failure`, `refund_request` — $9.03\%$ each).
  - **Languages (3):** `english` $= 47$ ($32.64\%$), `hindi` $= 39$ ($27.08\%$), `hinglish` $= 58$ ($40.28\%$).
  - **Priorities (4):** `low` $= 11$ ($7.64\%$), `medium` $= 84$ ($58.33\%$), `high` $= 38$ ($26.39\%$), `critical` $= 11$ ($7.64\%$).
  - **High-Risk Escalation (`requires_human=true`):** $49 / 144$ ($34.03\%$).
- **Resulting V4 Precision Limits:**
  - At $p = 0.85$ and $N = 144$, the 95% Wilson CI half-width is **$\pm 5.83\text{ pp}$**.
  - At per-category support $n_c = 10$, the 95% Wilson CI half-width is **$\pm 21.17\text{ pp}$** (`[0.55, 0.96]`), making per-class comparisons noisy.
  - At $N = 144$, a paired two-sided McNemar test for a **+3.0 percentage-point** improvement (the neural promotion stretch target) under a $10\%$ discordant pair rate achieves only **20.55% statistical power** ($\beta \approx 0.795$ false-negative probability).

---

## 2. Confidence Interval Precision Sample-Size Calculations

Using normal-approximation and Wilson score formulas ($\alpha = 0.05$, $z_{0.975} = 1.96$):

$$n = \left\lceil \frac{z_{1-\alpha/2}^2 \cdot p(1-p)}{E^2} \right\rceil$$

| Estimation Target | Assumed Rate ($p$) | Target 95% CI Half-Width ($E$) | Minimum Test $n$ Required | Implied Total Test $N$ Under V4 Proportions |
|---|---:|---:|---:|---:|
| Overall Category Accuracy | 0.85 | $\pm 3.0\text{ pp}$ | **545** | 545 |
| Overall Worst-Case Proportion | 0.50 | $\pm 3.0\text{ pp}$ | **1,068** | 1,068 |
| High-Precision Overall Estimate | 0.85 | $\pm 2.0\text{ pp}$ | **1,225** | 1,225 |
| Per-Language Subgroup (`EN`, `HI`, `HG`) | 0.85 | $\pm 5.0\text{ pp}$ | **196** per language | **739** (at $27.08\%$ min lang) |
| Tight Per-Language Subgroup | 0.85 | $\pm 4.0\text{ pp}$ | **307** per language | **1,134** (at $27.08\%$ min lang) |
| Per-Category Support (14 classes) | 0.85 | $\pm 10.0\text{ pp}$ | **49** per class | **800** (at $6.25\%$ min class) |
| High-Risk Recall Gate | 0.96 | $\pm 3.5\text{ pp}$ | **121** high-risk rows | **368** (or separate challenge set) |
| Critical Recall Zero-FN Bound ($\ge 95\%$) | 0.98 | Rule-of-three $3/N < 0.05$ | **60** critical rows | **786** (or enriched safety set) |

---

## 3. Paired Model Comparison Power Analysis (McNemar Test)

Under Connor's (1987) two-sided paired McNemar approximation ($\alpha = 0.05$) for discordant rate $\psi = p_{01} + p_{10}$ and paired accuracy/correctness margin $\Delta = p_{10} - p_{01}$:

$$N = \left\lceil \frac{\left(z_{1-\alpha/2}\sqrt{\psi} + z_{1-\beta}\sqrt{\psi - \Delta^2}\right)^2}{\Delta^2} \right\rceil$$

| Margin $\Delta$ | Discordant Rate $\psi$ | $N$ for 80% Power | $N$ for 90% Power | V4 Power ($N=144$) | Power at $N=400$ | Power at $N=750$ | Power at $N=1,000$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +2.0 pp | 0.06 | 1,175 | 1,572 | 16.43% | 37.16% | 60.91% | 73.37% |
| +2.0 pp | 0.08 | 1,568 | 2,098 | 13.50% | 29.25% | 49.07% | 60.90% |
| +2.0 pp | 0.10 | 1,960 | 2,623 | 11.76% | 24.37% | 40.98% | 51.60% |
| **+3.0 pp** | **0.06** | **521** | **697** | **31.09%** | **68.91%** | **91.99%** | **97.30%** |
| **+3.0 pp** | **0.08** | **696** | **930** | **24.53%** | **56.45%** | **82.90%** | **91.95%** |
| **+3.0 pp** | **0.10** | **870** | **1,164** | **20.55%** | **47.50%** | **73.92%** | **85.19%** |
| **+3.0 pp** | **0.12** | **1,045** | **1,397** | **17.90%** | **40.96%** | **66.03%** | **78.28%** |
| +4.0 pp | 0.08 | 391 | 522 | 39.54% | 80.98% | 97.33% | 99.44% |
| +4.0 pp | 0.10 | 489 | 653 | 32.82% | 71.72% | 93.53% | 98.01% |
| +5.0 pp | 0.10 | 312 | 417 | 47.48% | 88.83% | 99.18% | 99.90% |

---

## 4. Collection & Partitioning Implications for Dataset V5

1. **Why 1,000 Examples Total Is Not Sufficient as a Single Test Split:**  
   Even a 1,000-example total dataset (split 60/10/10/20 across train/val/cal/test) yields only $\approx 200$ test rows — achieving just $\sim 26\%\text{–}35\%$ McNemar power for $+3.0\text{ pp}$ and $\approx 15$ observations per category.
2. **Dataset V5 Collection Target:**
   - **Natural Public Operational Population (`data/v5/natural/`):** Collect **$\ge 3,000$ unique naturally sourced records** from multiple real human-authored open-licensed public corpora (Banking77, CFPB consumer narratives with real organization & date metadata, public customer support tweets, and Indian e-commerce/product reviews) so the locked natural test holdouts (including standard test, unseen-organization holdout, and future-time holdout) achieve **$N_{\text{test}} \ge 750\text{–}1,000+$**, providing $\ge 80\%$ McNemar power for $+3\text{ pp}$ at $\psi \le 0.09$.
   - **Explicit Multilingual Natural Gap Disclosure:** Because public open-license customer-support ticket archives with 14-class enterprise CRM labels are overwhelmingly English (with sparse Devanagari Hindi product reviews and minimal public Hinglish support tickets), we **explicitly quantify the remaining multilingual real-ticket requirement**: achieving $\pm 5\text{ pp}$ precision in **natural production Devanagari Hindi and Hinglish separately** requires collecting at least **$200$ native Hindi and $200$ Hinglish test tickets ($600+$ total multilingual test, $2,000+$ total multilingual tickets)** from an authorized partner CRM workflow.
   - **Separate Enriched Safety Challenge Population (`data/v5/challenge/`):** Maintain an independently authored safety & adversarial challenge suite ($\ge 150$ unique high-risk, hazard, fraud, privacy, prompt-injection, ambiguous, and negative-control scenarios across EN/HI/HG) to satisfy the $\ge 60$ critical-case zero-FN precision gate without distorting natural operational prevalence.

---

## 5. Realized Dataset V5 Post-Build Statistical Power & Gap Assessment

Across the finalized `data/v5/` corpus (`data/v5/dataset_v5_manifest.json`, $N = 4{,}144$ unique items):

| Split / Population | Realized Test $N$ | Realized Precision & Power | Comparison Against Pre-Specified Target |
|---|---:|---|---|
| **V5-Natural Standard Test** (`natural/test.jsonl`) | **750** | $\pm 2.55\text{ pp}$ Wilson CI at $p=0.85$; **82.9% McNemar power** for $+3\text{ pp}$ ($\psi=0.08$); all 14 categories $\ge 29$; 56 critical + 248 high (`304` high-risk) | **Meets/Exceeds target** ($\ge 739$ total; minor shortfall of $4$ critical rows inside `test` covered by `unseen_org` 52 + `future_time` 46 + `challenge` 95) |
| **V5-Natural Out-of-Distribution (`unseen_org` + `future_time`)** | **270 + 197 = 467** | **Zero org/date overlap**; $98$ additional critical cases; $\pm 3.24\text{ pp}$ combined OOD Wilson precision | **Exceeds generalization target** (V4 had $0$ org/time holdouts) |
| **V5-Multilingual Test (`multilingual/test.jsonl`)** | **190** (`93` HI, `77` HG, `20` EN) | Per-script Wilson CI at $p=0.85$: Hindi ($\pm 7.3\text{ pp}$), Hinglish ($\pm 8.0\text{ pp}$), Mixed ($n=40$, $\pm 11.1\text{ pp}$) | **Honest shortfall disclosed:** Narrowing Hinglish & Devanagari Hindi individually to $\pm 5.0\text{ pp}$ still requires collecting an additional **$+103$ Hindi** and **$+119$ Hinglish** independent test scenarios (targeted via Human Eval V2 + real pilot intake) |
| **V5-Challenge Suite** (`challenge/enriched_safety_challenge_v5.jsonl`) | **204** (`95` critical, `62` high) | **$95$ critical scenarios** achieves Rule-of-Three zero-FN 95% lower bound **$\ge 96.8\%$** ($1 - 3/95$) | **Exceeds $\ge 60$ critical target** cleanly |
