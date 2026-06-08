---
title: "Does the Favorite-Longshot Bias Exist in Polymarket Prediction Markets?"
author: "Masters Final Project"
date: "May 2026"
geometry: "margin=1in"
fontsize: 11pt
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \usepackage{caption}
---

## Abstract

We test whether the favorite-longshot bias (FLB)—high-probability events being systematically underpriced in betting markets—exists on Polymarket, a decentralized binary prediction market. Using 76,154 resolved binary markets (2022–2025) from the `warproxxx/poly_data` dataset, we find no evidence of the classic FLB. Instead, high-probability outcomes are systematically *overpriced*: markets with entry prices of 90–100 cents resolve YES only 85.6% of the time despite a 97.1% implied probability. A logit-on-logit regression yields β = 0.74 < 1, confirming this reversal across the full price range. A threshold strategy buying YES contracts above 70 cents loses $5.07 on average per 50-market portfolio (−10.1%) with a 96.1% probability of loss. The overpricing survives — and deepens — in a robustness check restricting to markets first-traded at least 24 hours before resolution. Conversely, markets priced below 10 cents are slightly *underpriced*, and a longshot-buying strategy produces a positive expected return of +$0.82 per run (30.4% P(loss)).

---

## 1. Introduction

The *favorite-longshot bias* (FLB) is one of the most replicated anomalies in wagering markets. In parimutuel horse racing, bettors systematically underbet high-probability outcomes (favorites) and overbet low-probability outcomes (longshots), producing a positive expected return for bettors who focus on favorites (Griffith 1949; Ali 1977). If Polymarket, a prediction market where participants trade binary YES/NO contracts for real money, exhibits the same bias, then a mechanical threshold strategy—buy YES whenever the first-trade price exceeds threshold *t*—should generate positive expected returns.

**Central question:** Does the favorite-longshot bias exist in Polymarket, and can a threshold-based strategy that exploits it generate positive expected returns after accounting for portfolio uncertainty?

---

## 2. Data

**Source.** We use the `warproxxx/poly_data` dataset (GitHub: https://github.com/warproxxx/poly_data), which provides two on-chain tables:

- `markets.csv` — 331,369 market records with question text, token identifiers, resolution time (`closedTime`), `neg_risk` flag (for multi-outcome grouped markets), and total volume.
- `trades.csv` — 149.6 million trade records (November 2022 onward) with `timestamp`, `market_id`, `price`, `nonusdc_side` (which prediction token was traded), and `usd_amount`.

**Sample construction.** We restrict to true binary markets (`neg_risk == False`) with a recorded resolution time, yielding 288,650 candidates. We join to `trades.csv` to obtain price histories. The *entry price* is the YES-token price on the first trade with `usd_amount ≥ $1`, excluding sub-dollar market-maker bootstrapping trades observed at market opening. The *outcome* is inferred from the last recorded trade: final YES price > 0.95 → YES (1); < 0.05 → NO (0); otherwise the market is discarded as ambiguous (9.8% of records). Each matched order fill appears twice in `trades.csv` (maker and taker perspectives), but since both carry the same price, first/last selection is unaffected.

**YES-token price adjustment.** When `nonusdc_side == token2`, the quoted price is for the NO token; we compute `YES price = 1 − price`.

**Final dataset.** 76,154 resolved binary markets: 34.8% resolve YES, 65.2% resolve NO. The lower base rate reflects that most Polymarket questions take the form "Will *unlikely event* X occur?", so NO outcomes dominate.

**Data scope.** `trades.csv` begins November 2022; markets created before that date have no trade records and are excluded. The dataset covers diverse question types: sports results, political outcomes, cryptocurrency prices, and geopolitical events.

---

## 3. Methods

### 3.1 Calibration Analysis

We bin all 76,154 markets into ten equal-width bins by entry price and compute the empirical win rate per bin. Under perfect calibration the win rate equals the bin's mean entry price. Positive "edge" signals underpricing (favorable for buyers); negative edge signals overpricing.

We then fit a logit-on-logit regression:

$$\text{logit}\bigl(\hat{P}(\text{YES} \mid p)\bigr) = \alpha + \beta \cdot \text{logit}(p)$$

where *p* is the entry price (clipped to [10⁻⁶, 1−10⁻⁶]) and the outcome is binary. Under perfect calibration, α = 0, β = 1. The classic FLB predicts β > 1 (favorites underpriced). We report β, α, and Brier scores for both the fitted model and the naïve baseline.

### 3.2 Monte Carlo Simulation

For threshold *t*, the *qualifying pool* consists of all markets with first_yes_price ≥ *t* (for favorites) or ≤ *t* (for longshots). A simulated trader buys $1 of YES per participating market. Each of 10,000 runs:

1. Randomly samples *k* markets without replacement from the pool.
2. Computes per-market profit: +(1 − entry price) if YES, −(entry price) if NO.
3. Sums to a total portfolio return.

We report mean return, standard deviation, 5th percentile, and P(loss). The base case uses *t* = 0.70, *k* = 50 for the favorites strategy, and *t* = 0.10, *k* = 50 for a longshot comparison. **Note:** this Monte Carlo captures sampling variance over realized history (bootstrap), not future distributional uncertainty.

### 3.3 Sensitivity Analysis

We vary threshold *t* ∈ {0.60, 0.70, 0.80, 0.90} with *k* = 50 fixed, and portfolio size *k* ∈ {10, 25, 50, 100} with *t* = 0.70 fixed.

### 3.4 Robustness: Pre-Event Filter

To test whether late-listing of markets (first trades occurring during events) drives the overpricing pattern, we restrict to markets whose first meaningful trade was recorded ≥ 24 hours before `closedTime` and re-run the calibration.

### 3.5 Category Sensitivity

We classify each market into one of four categories using keyword matching on the `question` field: *crypto* (keywords: bitcoin, ethereum, btc, eth, solana, etc.), *politics* (trump, election, vote, congress, etc.), *sports* (nba, nfl, championship, match, tournament, etc.), and *other* (residual). We then repeat the Monte Carlo simulation for each category separately at each threshold *t* ∈ {0.60, 0.70, 0.80, 0.90} with *k* = 50, to assess whether the overpricing is uniform or concentrated in particular market types.

---

## 4. Results

### 4.1 Calibration

Table 1 presents the calibration results for the full 76,154-market sample. The data show a systematic pattern of *overpricing* in high-probability bins: markets with mean entry price of 97.1 cents resolve YES only 85.6% of the time (−11.5 pp gap). The overpricing grows with price above 60 cents. Markets below 20 cents show a small positive edge (+1.0–1.7%), consistent with mild underpricing of longshots.

**Table 1: Calibration by Entry Price Bin (full sample, n = 76,154)**

| Price Bin | N | Mean Price | Actual Win Rate | Edge |
|-----------|---:|----------:|----------------:|-----:|
| 0–10%  | 20,576 | 3.2% | 4.9% | **+1.7%** |
| 10–20% |  7,173 | 15.4% | 16.4% | **+1.0%** |
| 20–30% |  5,923 | 25.5% | 24.4% | −1.1% |
| 30–40% |  5,127 | 35.6% | 33.9% | −1.7% |
| 40–50% | 13,295 | 47.8% | 46.8% | −0.9% |
| 50–60% | 12,778 | 52.6% | 52.5% | −0.2% |
| 60–70% |  3,124 | 65.5% | 59.9% | **−5.7%** |
| 70–80% |  2,486 | 75.7% | 66.9% | **−8.8%** |
| 80–90% |  2,012 | 85.8% | 75.6% | **−10.2%** |
| 90–100% | 3,660 | 97.1% | 85.6% | **−11.5%** |

Figure 1 plots the calibration curve and logistic regression fit. The empirical bins deviate substantially below the 45° line above 60 cents.

![Figure 1: Calibration curve (left) and logit-on-logit regression fit (right). Bubble size proportional to number of markets in bin.](figures/fig1_calibration.png)

### 4.2 Logistic Regression

The logit-on-logit regression yields **β = 0.743, α = −0.156**. Because β < 1, actual win probabilities rise more slowly with market price than the market implies — the opposite of the FLB prediction (β > 1). The fitted model achieves Brier score 0.1684 versus 0.1690 for the naïve raw-price baseline, reflecting meaningful divergence from the 45° calibration line.

### 4.3 Monte Carlo: Favorites Strategy

With threshold *t* = 0.70 and *k* = 50, the qualifying pool contains 8,447 markets that resolved YES 77.0% of the time. Simulation results:

| Statistic | Value |
|-----------|------:|
| Mean return | −$5.07 |
| Std deviation | $2.92 |
| 5th percentile | −$10.02 |
| 95th percentile | −$0.34 |
| P(loss) | **96.1%** |

The distribution (Figure 2) is tightly negative. Even the 95th-percentile run ends in a loss. The strategy fails not from high variance but from a deeply negative mean.

![Figure 2: Distribution of portfolio returns across 10,000 Monte Carlo runs (favorites strategy: threshold ≥ 70¢, k = 50 markets).](figures/fig2_monte_carlo.png)

### 4.4 Sensitivity Analysis

Table 2 shows that negative expected returns are robust across all tested parameters. Higher thresholds concentrate the pool in more-overpriced markets, worsening losses. Larger *k* amplifies the negative mean and drives P(loss) toward certainty.

**Table 2A: Sensitivity to threshold (k = 50 fixed)**

| Threshold | Pool | Win Rate | Mean Return | 5th Pct | P(Loss) |
|-----------|-----:|---------:|------------:|--------:|--------:|
| ≥60¢ | 11,752 | 71.9% | −$4.44 | −$9.61 | 92.8% |
| ≥70¢ |  8,447 | 77.0% | −$5.07 | −$10.02 | 96.1% |
| ≥80¢ |  6,039 | 81.1% | −$5.58 | −$10.25 | 98.6% |
| ≥90¢ |  3,891 | 85.4% | −$5.68 |  −$9.998 | 99.7% |

**Table 2B: Sensitivity to portfolio size (threshold ≥ 70¢)**

| k | Mean Return | Std | 5th Pct | P(Loss) |
|---|------------:|----:|--------:|--------:|
| 10 | −$1.01 | $1.31 | −$3.33 | 75.6% |
| 25 | −$2.54 | $2.06 | −$6.03 | 89.7% |
| 50 | −$5.07 | $2.92 | −$10.02 | 96.1% |
| 100 | −$10.11 | $4.08 | −$16.97 | 99.6% |

![Figure 3: Sensitivity analysis. Left: returns by entry threshold (k = 50). Right: returns by portfolio size (threshold ≥ 70¢).](figures/fig3_sensitivity.png)

### 4.5 Robustness Check: Pre-Event Filter

To test whether our result is driven by markets where the first trade occurs *during* the event (e.g., a live sports bet first traded in the final quarter when the outcome is largely known), we restrict to the 47,767 markets (62.7% of the full sample) whose first meaningful trade was recorded ≥ 24 hours before `closedTime`. Table 3 shows the calibration on this subset.

**Table 3: Calibration after pre-event filter (first trade ≥ 24h before close, n = 47,767)**

| Price Bin | N | Mean Price | Actual Win Rate | Edge |
|-----------|---:|----------:|----------------:|-----:|
| 0–10%  | 15,175 | 3.7% | 5.8% | **+2.1%** |
| 10–20% |  6,263 | 15.4% | 16.1% | **+0.8%** |
| 20–30% |  4,827 | 25.4% | 24.1% | −1.3% |
| 30–40% |  3,881 | 35.6% | 32.7% | −2.9% |
| 40–50% |  6,337 | 47.3% | 42.7% | **−4.6%** |
| 50–60% |  4,390 | 54.0% | 52.7% | −1.3% |
| 60–70% |  2,255 | 65.7% | 58.5% | **−7.1%** |
| 70–80% |  1,835 | 75.7% | 66.0% | **−9.8%** |
| 80–90% |  1,374 | 85.9% | 71.9% | **−13.9%** |
| 90–100% | 1,430 | 95.5% | 69.4% | **−26.1%** |

The overpricing of high-probability markets *deepens* after the late-listing filter: the 90–100% bin gap widens from −11.5 pp to −26.1 pp. Late-listed markets are not the source of the anomaly; rather, even markets traded far in advance of resolution show systematic favorite overpricing.

### 4.6 Category Sensitivity

Table 4 presents Monte Carlo results at the ≥70¢ threshold broken down by market category (k = 50, 10,000 runs). All four categories exhibit negative expected returns, confirming that the overpricing is not a single-category artifact. Full threshold × category results (t ∈ {0.60, 0.70, 0.80, 0.90}) are in `results/sensitivity_category.csv`.

**Table 4: Category sensitivity at ≥70¢ threshold (k = 50, 10,000 runs)**

| Category | N (sample) | Pool (≥70¢) | Win Rate | Mean Return | P(Loss) |
|----------|----------:|------------:|---------:|------------:|--------:|
| Crypto   | 25,655 | 2,394 | 88.5% | −$1.51 | 75.1% |
| Sports   | 21,490 | 2,680 | 77.5% | −$4.58 | 94.9% |
| Politics |  8,319 | 1,437 | 70.8% | −$6.65 | 98.8% |
| Other    | 20,690 | 1,936 | 66.7% | −$9.09 | 99.8% |
| **All**  | **76,154** | **8,447** | **77.0%** | **−$5.07** | **96.1%** |

The distribution is striking. *Crypto* markets show the mildest overpricing: mean return −$1.51 and P(loss) 75%, well below the aggregate 96.1%. This likely reflects heavier informed participation from traders with independent price signals (e.g., futures or perpetual swap markets), which keeps crypto prediction prices better calibrated. *Politics* and *sports* show moderate-to-severe overpricing. The *other* category — a heterogeneous residual including entertainment, weather, and miscellaneous geopolitical events — is the most severely mispriced, with a win rate of just 66.7% despite a ≥70¢ threshold and a mean loss of −$9.09 per run (P(loss) 99.8%). The category analysis confirms that the aggregate overpricing is pervasive rather than driven by any single market type, with crypto as the partial exception.

---

## 5. Conclusion

We find no evidence of the classic favorite-longshot bias in Polymarket. The empirical pattern is the reverse: high-probability markets are systematically overpriced, a pattern that strengthens in a pre-event robustness check. The logistic regression coefficient β = 0.74 < 1 confirms that market prices overstate the probability of likely events across the full sample.

**Favorites strategy fails.** A threshold-based strategy buying YES contracts priced above 70 cents produces a mean loss of −$5.07 per 50-market portfolio (−10.1%), with 96.1% probability of loss. This result is robust to threshold choice and portfolio size, and deepens after filtering to pre-event trades.

**Longshot strategy shows promise.** The inverse pattern is present and tradable in the opposite direction: markets priced below 10 cents show a +1.7% per-dollar positive edge. A parallel Monte Carlo buying 50 longshot markets ($1 each) produces a mean return of **+$0.82** (30.4% P(loss)), suggesting longshots are *underpriced* rather than overpriced. This is the opposite of the classic horse-racing FLB. Notably, the longshot portfolio deploys only ~$1.60 of capital on average (average price ≈ 3.2¢ × 50 markets), so the +$0.82 mean gain represents approximately **+51% return on capital**—far exceeding the −12.7% return on capital for the favorites strategy (~$40 deployed at ≈ 80¢ average price).

**Interpretation.** Participants on Polymarket appear to assign too much probability to already-likely events — a pattern consistent with overconfidence in high-certainty outcomes documented in other prediction markets (Wolfers & Zitzewitz, 2004). The asymmetry (longshot underpricing, favorite overpricing) suggests market participants may not be the same type of bettor population as horse-racing bettors, or that arbitrage constraints prevent correction in the high-price range.

**Answering the central question:** The favorite-longshot bias as traditionally defined does not hold in Polymarket. The proposed threshold strategy generates consistent negative expected returns. A contrarian approach—targeting *underpriced longshots* rather than favorites—is the direction supported by this evidence.

---

## References

- Ali, M. M. (1977). "Probability and utility estimates for racetrack bettors." *Journal of Political Economy*, 85(4), 803–815.
- Griffith, R. M. (1949). "Odds adjustments by American horse-race bettors." *The American Journal of Psychology*, 62(2), 290–294.
- warproxxx. (2024). *poly_data: Polymarket historical data*. GitHub. https://github.com/warproxxx/poly_data
- Wolfers, J., & Zitzewitz, E. (2004). "Prediction markets." *Journal of Economic Perspectives*, 18(2), 107–126.
