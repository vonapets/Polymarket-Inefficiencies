"""
Favorite-Longshot Bias in Polymarket Prediction Markets
========================================================
Data source: warproxxx/poly_data (https://github.com/warproxxx/poly_data)
  markets.csv  - market metadata (id, question, closedTime, neg_risk, tokens)
  trades.csv   - all on-chain trades (timestamp, market_id, price, nonusdc_side, usd_amount)

Usage:
  python analysis.py

Outputs are written to ./figures/ and ./results/
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from scipy import stats

warnings.filterwarnings('ignore')
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKETS_CSV = os.path.join(BASE, "markets.csv")
TRADES_CSV  = os.path.join(BASE, "trades.csv")
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
FIG_DIR     = os.path.join(OUT_DIR, "figures")
RES_DIR     = os.path.join(OUT_DIR, "results")
CACHE_PATH  = os.path.join(RES_DIR, "market_prices.parquet")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

STYLE = {
    "figure.figsize": (8, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
}
plt.rcParams.update(STYLE)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 0 — Data preparation
# ══════════════════════════════════════════════════════════════════════════════

MIN_TRADE_USD = 1.0   # minimum $ size for a trade to count as "meaningful"

def build_market_dataset(force_rebuild: bool = False) -> pd.DataFrame:
    """
    For each resolved binary market extract:
      first_yes_price  – YES-token price on first meaningful trade (usd_amount >= $1)
      last_yes_price   – YES-token price on last trade (used to infer outcome)
      trade_count      – total trades in market

    Outcome inference: last_yes_price > 0.95 → YES (1), < 0.05 → NO (0).
    Markets with ambiguous final price are dropped.

    YES-token price correction:
      nonusdc_side == 'token1' → price is YES price (no adjustment)
      nonusdc_side == 'token2' → price is NO price  → YES price = 1 – price

    Notes:
      • trades.csv records each matched order fill TWICE (maker + taker perspectives).
        Both rows carry the same price, so first/last selection is unaffected.
      • Very first rows per market are often tiny MM bootstrap trades ($0.001).
        The MIN_TRADE_USD filter removes those for the entry-price calculation.
      • Outcome is inferred from the last trade regardless of size, since by
        resolution convergence is full (prices at 0.001 or 0.999).
    """
    if not force_rebuild and os.path.exists(CACHE_PATH):
        print("  Loading cached market dataset …")
        return pd.read_parquet(CACHE_PATH)

    print("  Reading markets.csv …")
    markets = pd.read_csv(
        MARKETS_CSV,
        usecols=["id", "question", "closedTime", "neg_risk", "volume"],
        dtype={"id": "int64"},
    )
    markets["closedTime"] = pd.to_datetime(markets["closedTime"], utc=True, errors="coerce")
    markets["volume"] = pd.to_numeric(markets["volume"], errors="coerce")

    # Keep only true binary markets with a resolved closedTime
    markets = markets[
        (markets["neg_risk"].astype(str) == "False") &
        (markets["closedTime"].notna())
    ].copy()
    valid_ids = set(markets["id"].tolist())
    print(f"  Binary resolved markets in metadata: {len(markets):,}")

    # ── Scan trades.csv with polars (lazy) ────────────────────────────────────
    print("  Scanning trades.csv with polars (this takes a few minutes) …")

    base = (
        pl.scan_csv(TRADES_CSV, infer_schema_length=10000)
        .with_columns([
            pl.col("market_id").cast(pl.Int64),
            pl.col("price").cast(pl.Float64),
            pl.col("usd_amount").cast(pl.Float64),
            pl.when(pl.col("nonusdc_side") == "token1")
              .then(pl.col("price").cast(pl.Float64))
              .otherwise(1.0 - pl.col("price").cast(pl.Float64))
              .alias("yes_price"),
        ])
        .filter(pl.col("market_id").is_in(list(valid_ids)))
    )

    # First meaningful entry price (usd_amount >= $1 to skip MM bootstrapping trades)
    # Also record first_ts for robustness check (filter markets where first trade < 24h before close)
    first_prices = (
        base
        .filter(pl.col("usd_amount") >= MIN_TRADE_USD)
        .group_by("market_id")
        .agg([
            pl.col("yes_price").sort_by("timestamp").first().alias("first_yes_price"),
            pl.col("timestamp").sort_by("timestamp").first().alias("first_ts"),
            pl.len().alias("n_meaningful_trades"),
        ])
        .collect()
    )

    # Last trade for outcome inference (no size filter — convergence is always clear)
    last_prices = (
        base
        .group_by("market_id")
        .agg([
            pl.col("yes_price").sort_by("timestamp").last().alias("last_yes_price"),
            pl.len().alias("trade_count"),
        ])
        .collect()
    )

    result = first_prices.join(last_prices, on="market_id", how="inner")
    print(f"  Markets with trades: {len(result):,}")

    # ── Join and infer outcomes ───────────────────────────────────────────────
    df = result.to_pandas()
    df = df.merge(
        markets[["id", "question", "closedTime", "volume"]],
        left_on="market_id", right_on="id", how="inner"
    )

    df["resolved_yes"] = np.where(
        df["last_yes_price"] > 0.95, 1,
        np.where(df["last_yes_price"] < 0.05, 0, np.nan)
    )
    n_total = len(df)
    df = df.dropna(subset=["resolved_yes"])
    df["resolved_yes"] = df["resolved_yes"].astype(int)
    n_ambiguous = n_total - len(df)
    print(f"  Dropped {n_ambiguous:,} ambiguous markets ({100*n_ambiguous/n_total:.1f}%)")
    print(f"  Final dataset: {len(df):,} resolved markets "
          f"({df['resolved_yes'].mean()*100:.1f}% YES)")

    df.to_parquet(CACHE_PATH, index=False)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Calibration & FLB verification
# ══════════════════════════════════════════════════════════════════════════════

def compute_calibration(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Bin markets by first_yes_price and compute empirical win rate per bin."""
    bins = np.linspace(0, 1, n_bins + 1)
    labels = [f"{int(bins[i]*100)}–{int(bins[i+1]*100)}%" for i in range(n_bins)]
    df = df.copy()
    df["bin"] = pd.cut(df["first_yes_price"], bins=bins, labels=labels, include_lowest=True)
    cal = (
        df.groupby("bin", observed=True)
        .agg(
            n_markets=("resolved_yes", "count"),
            mean_price=("first_yes_price", "mean"),
            actual_win_rate=("resolved_yes", "mean"),
        )
        .reset_index()
    )
    cal["implied_prob"] = cal["mean_price"]
    cal["edge"] = cal["actual_win_rate"] - cal["implied_prob"]
    return cal


def run_logistic_regression(df: pd.DataFrame):
    """
    Logistic regression: outcome ~ logit(first_yes_price).
    Under perfect calibration: intercept ≈ 0, coefficient ≈ 1.
    FLB for favorites ⟺ coefficient > 1 (favorites underpriced relative to reality).
    """
    eps = 1e-6
    p = df["first_yes_price"].clip(eps, 1 - eps)
    logit_p = np.log(p / (1 - p)).values.reshape(-1, 1)
    y = df["resolved_yes"].values

    lr = LogisticRegression(fit_intercept=True, max_iter=1000)
    lr.fit(logit_p, y)

    coef = lr.coef_[0][0]
    intercept = lr.intercept_[0]

    # Brier score (lower = better calibrated)
    p_hat = lr.predict_proba(logit_p)[:, 1]
    brier = brier_score_loss(y, p_hat)
    baseline_brier = brier_score_loss(y, p)

    return {
        "model": lr,
        "coef": coef,
        "intercept": intercept,
        "brier_model": brier,
        "brier_baseline": baseline_brier,
        "logit_p": logit_p.flatten(),
        "p_raw": p.values,
        "y": y,
        "p_hat": p_hat,
    }


def plot_calibration(cal: pd.DataFrame, lr_result: dict, df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Panel A: Calibration curve ────────────────────────────────────────────
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration", alpha=0.6)
    ax.scatter(
        cal["mean_price"], cal["actual_win_rate"],
        s=cal["n_markets"].clip(upper=2000) / 5,
        c=cal["edge"], cmap="RdYlGn", vmin=-0.1, vmax=0.1,
        edgecolors="k", linewidths=0.5, zorder=5
    )
    ax.set_xlabel("Market price (implied prob.)")
    ax.set_ylabel("Empirical win rate")
    ax.set_title("A. Calibration by Price Bin\n(bubble size ∝ n markets)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=9)

    # Annotate bins with label + n
    for _, row in cal.iterrows():
        ax.annotate(
            f"n={row['n_markets']:,}",
            (row["mean_price"], row["actual_win_rate"]),
            textcoords="offset points", xytext=(4, 4), fontsize=7, alpha=0.7
        )

    # ── Panel B: Logistic regression fit ─────────────────────────────────────
    ax2 = axes[1]
    p_grid = np.linspace(0.01, 0.99, 300)
    logit_grid = np.log(p_grid / (1 - p_grid)).reshape(-1, 1)
    coef, intercept = lr_result["coef"], lr_result["intercept"]
    p_fitted = 1 / (1 + np.exp(-(intercept + coef * logit_grid.flatten())))

    ax2.plot(p_grid, p_grid, "k--", lw=1.2, label="Perfect calibration", alpha=0.6)
    ax2.plot(p_grid, p_fitted, "steelblue", lw=2.2,
             label=f"Logit-fit (β={coef:.3f}, α={intercept:.3f})")
    ax2.scatter(cal["mean_price"], cal["actual_win_rate"],
                s=50, c="tomato", zorder=5, label="Empirical bins")
    ax2.set_xlabel("Market price (implied prob.)")
    ax2.set_ylabel("P(YES | price)")
    ax2.set_title(f"B. Logistic Regression Fit\n"
                  f"Brier: model={lr_result['brier_model']:.4f}, "
                  f"naïve={lr_result['brier_baseline']:.4f}")
    ax2.legend(fontsize=9)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_calibration.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig1_calibration.png")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Monte Carlo simulation
# ══════════════════════════════════════════════════════════════════════════════

def monte_carlo(pool: pd.DataFrame, k: int = 50, n_runs: int = 10_000) -> np.ndarray:
    """
    Sample k markets (w/o replacement) from pool.
    Buy $1 of YES each. Profit per market:
      +( 1 – entry_price )  if YES
      –( entry_price )      if NO
    Returns array of total portfolio returns (length n_runs).
    """
    prices = pool["first_yes_price"].values
    outcomes = pool["resolved_yes"].values
    n = len(pool)
    returns = np.empty(n_runs)
    rng = np.random.default_rng(42)
    for i in range(n_runs):
        idx = rng.choice(n, size=min(k, n), replace=False)
        p = prices[idx]
        o = outcomes[idx]
        profit = np.where(o == 1, 1 - p, -p)
        returns[i] = profit.sum()
    return returns


def plot_monte_carlo(returns: np.ndarray, threshold: float, k: int):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(returns, bins=80, color="steelblue", edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.axvline(0, color="crimson", lw=2, label="Break-even")
    mean_r = returns.mean()
    p5 = np.percentile(returns, 5)
    ax.axvline(mean_r, color="gold", lw=1.8, linestyle="--", label=f"Mean = ${mean_r:+.2f}")
    ax.axvline(p5, color="orange", lw=1.8, linestyle=":", label=f"5th pct = ${p5:+.2f}")
    prob_loss = (returns < 0).mean()
    ax.set_xlabel(f"Portfolio return ($) — k={k} markets per run")
    ax.set_ylabel("Frequency (10,000 runs)")
    ax.set_title(f"Monte Carlo Portfolio Returns\n"
                 f"Threshold ≥ {int(threshold*100)}¢ | "
                 f"P(loss) = {prob_loss:.1%} | "
                 f"σ = ${returns.std():.2f}")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_monte_carlo.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig2_monte_carlo.png")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Sensitivity analysis
# ══════════════════════════════════════════════════════════════════════════════

def sensitivity_analysis(df: pd.DataFrame):
    thresholds = [0.60, 0.70, 0.80, 0.90]
    k_values   = [10, 25, 50, 100]
    n_runs     = 10_000

    # ── 3A: Vary threshold (k=50 fixed) ─────────────────────────────────────
    rows_t = []
    for t in thresholds:
        pool = df[df["first_yes_price"] >= t]
        if len(pool) < 10:
            continue
        r = monte_carlo(pool, k=50, n_runs=n_runs)
        rows_t.append({
            "threshold": f"≥{int(t*100)}¢",
            "pool_size": len(pool),
            "yes_rate": pool["resolved_yes"].mean(),
            "mean_return": r.mean(),
            "std_return": r.std(),
            "p5_return": np.percentile(r, 5),
            "p_loss": (r < 0).mean(),
        })
    sens_t = pd.DataFrame(rows_t)

    # ── 3B: Vary k (threshold=0.70 fixed) ────────────────────────────────────
    pool_base = df[df["first_yes_price"] >= 0.70]
    rows_k = []
    for k in k_values:
        r = monte_carlo(pool_base, k=k, n_runs=n_runs)
        rows_k.append({
            "k": k,
            "mean_return": r.mean(),
            "std_return": r.std(),
            "p5_return": np.percentile(r, 5),
            "p_loss": (r < 0).mean(),
        })
    sens_k = pd.DataFrame(rows_k)

    return sens_t, sens_k


def plot_sensitivity(sens_t: pd.DataFrame, sens_k: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Panel A: threshold sensitivity ───────────────────────────────────────
    ax = axes[0]
    x = np.arange(len(sens_t))
    w = 0.28
    ax.bar(x - w, sens_t["mean_return"], w, label="Mean return", color="steelblue", alpha=0.85)
    ax.bar(x,     sens_t["p5_return"],  w, label="5th pct",    color="salmon",    alpha=0.85)
    ax.bar(x + w, sens_t["p_loss"] * sens_t["mean_return"].abs().max() * 2,
           w, label="P(loss) [scaled]", color="gold", alpha=0.85)
    ax.axhline(0, color="k", lw=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(sens_t["threshold"])
    ax.set_xlabel("Entry price threshold")
    ax.set_ylabel("Portfolio return ($) or scaled P(loss)")
    ax.set_title("A. Sensitivity to Entry Threshold\n(k = 50 markets, 10,000 runs)")
    ax.legend(fontsize=9)

    # Annotate pool sizes
    for i, row in sens_t.iterrows():
        ax.text(i - w, row["mean_return"] + 0.05, f"n={row['pool_size']:,}",
                ha="center", fontsize=7.5, va="bottom")

    # ── Panel B: k sensitivity ────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(sens_k["k"], sens_k["mean_return"], "o-", color="steelblue",
             lw=2, ms=7, label="Mean return")
    ax2.fill_between(
        sens_k["k"],
        sens_k["mean_return"] - sens_k["std_return"],
        sens_k["mean_return"] + sens_k["std_return"],
        alpha=0.2, color="steelblue", label="±1 σ"
    )
    ax2.plot(sens_k["k"], sens_k["p5_return"], "s--", color="salmon",
             lw=1.5, ms=6, label="5th pct")
    ax2_r = ax2.twinx()
    ax2_r.plot(sens_k["k"], sens_k["p_loss"] * 100, "^:", color="gray",
               lw=1.5, ms=6, label="P(loss) %")
    ax2_r.set_ylabel("P(loss) %", color="gray")
    ax2_r.tick_params(axis="y", labelcolor="gray")
    ax2.axhline(0, color="k", lw=0.8, linestyle="--")
    ax2.set_xlabel("Portfolio size k (markets per run)")
    ax2.set_ylabel("Portfolio return ($)")
    ax2.set_title("B. Sensitivity to Portfolio Size\n(threshold ≥ 70¢, 10,000 runs)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_sensitivity.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig3_sensitivity.png")


# ══════════════════════════════════════════════════════════════════════════════
# ROBUSTNESS CHECK — restrict to pre-event entries (first trade ≥24h before close)
# ══════════════════════════════════════════════════════════════════════════════

def robustness_pre_event(df: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict to markets where the first meaningful trade occurred at least 24 hours
    before closedTime.  This filters out markets first-traded mid-event (e.g. live
    sports bets where someone first trades during the 4th quarter when the outcome
    is already clear).
    Returns the filtered dataframe and prints a comparison calibration table.
    """
    df2 = df.copy()
    df2["first_ts"] = pd.to_datetime(df2["first_ts"], utc=True, errors="coerce")
    df2["closedTime"] = pd.to_datetime(df2["closedTime"], utc=True, errors="coerce")
    df2["hours_before_close"] = (df2["closedTime"] - df2["first_ts"]).dt.total_seconds() / 3600

    pre = df2[df2["hours_before_close"] >= 24].copy()
    n_dropped = len(df2) - len(pre)
    print(f"\n  Pre-event filter (≥24h): kept {len(pre):,} / {len(df2):,} markets "
          f"({n_dropped:,} dropped, {100*n_dropped/len(df2):.1f}%)")

    cal_pre = compute_calibration(pre, n_bins=10)
    print("\n  Calibration (pre-event subset):")
    print(cal_pre[["bin", "n_markets", "mean_price", "actual_win_rate", "edge"]].to_string(index=False))

    cal_pre.to_csv(os.path.join(RES_DIR, "calibration_pre_event.csv"), index=False)
    return pre


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY SENSITIVITY — Monte Carlo by market category × threshold
# ══════════════════════════════════════════════════════════════════════════════

def categorize(q: str) -> str:
    q = str(q).lower()
    if any(k in q for k in ["bitcoin", "ethereum", "crypto", "btc", "eth",
                              "solana", "xrp", "doge", "bnb", "usdc", "defi",
                              "blockchain", "token", "nft"]):
        return "crypto"
    if any(k in q for k in ["trump", "biden", "harris", "election", "president",
                              "vote", "congress", "senate", "democrat", "republican",
                              "governor", "parliament", "prime minister", "referendum",
                              "gop", "poll"]):
        return "politics"
    if any(k in q for k in ["nba", "nfl", "mlb", "nhl", "super bowl", "championship",
                              "playoffs", "world cup", "league", "match", "game",
                              "tournament", "cup", "vs.", " vs ", "win the",
                              "soccer", "football", "basketball", "baseball", "tennis",
                              "golf", "ufc", "boxing", "racing"]):
        return "sports"
    return "other"


def category_sensitivity(df: pd.DataFrame, thresholds: list[float] = None,
                          k: int = 50, n_runs: int = 10_000) -> pd.DataFrame:
    if thresholds is None:
        thresholds = [0.60, 0.70, 0.80, 0.90]

    df2 = df.copy()
    df2["category"] = df2["question"].apply(categorize)

    cat_counts = df2["category"].value_counts()
    print(f"\n  Category breakdown: {cat_counts.to_dict()}")

    rows = []
    categories = ["crypto", "politics", "sports", "other", "all"]
    for cat in categories:
        subset = df2 if cat == "all" else df2[df2["category"] == cat]
        for t in thresholds:
            pool = subset[subset["first_yes_price"] >= t]
            if len(pool) < k:
                print(f"  Skipping {cat} @ t={t:.0%}: pool too small ({len(pool)})")
                continue
            rets = monte_carlo(pool, k=k, n_runs=n_runs)
            rows.append({
                "category": cat,
                "threshold": f"≥{int(t*100)}¢",
                "pool_size": len(pool),
                "win_rate": round(float(pool["resolved_yes"].mean()), 4),
                "mean_return": round(float(rets.mean()), 4),
                "std_return": round(float(rets.std()), 4),
                "p5_return": round(float(np.percentile(rets, 5)), 4),
                "p_loss": round(float((rets < 0).mean()), 4),
            })

    result = pd.DataFrame(rows)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Main execution
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("  Favorite-Longshot Bias: Polymarket Analysis")
    print("="*60)

    # ── 0. Data ───────────────────────────────────────────────────────────────
    print("\n[0] Building market dataset …")
    df = build_market_dataset(force_rebuild=False)

    # ── 1. Calibration ────────────────────────────────────────────────────────
    print("\n[1] Calibration & FLB verification …")
    cal = compute_calibration(df, n_bins=10)
    lr_result = run_logistic_regression(df)

    print(f"  Logistic regression: β = {lr_result['coef']:.4f}, "
          f"α = {lr_result['intercept']:.4f}")
    print(f"  (β > 1 indicates favorites underpriced → FLB present)")
    print(f"  Brier score: model={lr_result['brier_model']:.4f}, "
          f"raw price={lr_result['brier_baseline']:.4f}")

    print("\n  Calibration table:")
    print(cal[["bin", "n_markets", "mean_price", "actual_win_rate", "edge"]].to_string(index=False))

    plot_calibration(cal, lr_result, df)
    cal.to_csv(os.path.join(RES_DIR, "calibration_table.csv"), index=False)

    # ── 2. Monte Carlo (base case: t=0.70, k=50) ─────────────────────────────
    print("\n[2] Monte Carlo simulation (threshold=0.70, k=50) …")
    pool_70 = df[df["first_yes_price"] >= 0.70]
    print(f"  Pool size: {len(pool_70):,} markets "
          f"({pool_70['resolved_yes'].mean()*100:.1f}% resolve YES)")
    returns = monte_carlo(pool_70, k=50, n_runs=10_000)

    mc_summary = {
        "threshold": 0.70,
        "k": 50,
        "pool_size": len(pool_70),
        "pool_yes_rate": float(pool_70["resolved_yes"].mean()),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "p5_return": float(np.percentile(returns, 5)),
        "p95_return": float(np.percentile(returns, 95)),
        "p_loss": float((returns < 0).mean()),
    }
    print(f"  Mean return: ${returns.mean():+.4f} | "
          f"Std: ${returns.std():.4f} | "
          f"5th pct: ${np.percentile(returns,5):+.4f} | "
          f"P(loss): {(returns<0).mean():.1%}")
    plot_monte_carlo(returns, threshold=0.70, k=50)

    # ── 2b. Longshot Monte Carlo (t ≤ 0.10, k=50) ───────────────────────────
    pool_long = df[df["first_yes_price"] <= 0.10]
    r_long = monte_carlo(pool_long, k=50, n_runs=10_000)
    mc_longshot = {
        "threshold_max": 0.10,
        "k": 50,
        "pool_size": len(pool_long),
        "pool_yes_rate": float(pool_long["resolved_yes"].mean()),
        "mean_return": float(r_long.mean()),
        "std_return": float(r_long.std()),
        "p_loss": float((r_long < 0).mean()),
    }
    print(f"  Longshot pool (≤10¢): {len(pool_long):,} markets, "
          f"mean return ${r_long.mean():+.4f}, P(loss) {(r_long<0).mean():.1%}")

    # ── 3. Sensitivity ────────────────────────────────────────────────────────
    print("\n[3] Sensitivity analysis …")
    sens_t, sens_k = sensitivity_analysis(df)
    print("\n  Threshold sensitivity (k=50):")
    print(sens_t.to_string(index=False))
    print("\n  Portfolio-size sensitivity (t=0.70):")
    print(sens_k.to_string(index=False))
    plot_sensitivity(sens_t, sens_k)

    sens_t.to_csv(os.path.join(RES_DIR, "sensitivity_threshold.csv"), index=False)
    sens_k.to_csv(os.path.join(RES_DIR, "sensitivity_k.csv"), index=False)

    # ── 4. Robustness: pre-event filter ──────────────────────────────────────
    print("\n[4] Robustness check: first trade ≥ 24h before close …")
    df_pre = robustness_pre_event(df)

    # ── 5. Category sensitivity ───────────────────────────────────────────────
    print("\n[5] Category sensitivity analysis …")
    cat_sens = category_sensitivity(df, thresholds=[0.60, 0.70, 0.80, 0.90], k=50)
    print("\n  Category × threshold sensitivity (favorites strategy, k=50):")
    print(cat_sens.to_string(index=False))
    cat_sens.to_csv(os.path.join(RES_DIR, "sensitivity_category.csv"), index=False)

    # ── Save summary ──────────────────────────────────────────────────────────
    summary = {
        "n_markets_total": int(len(df)),
        "n_markets_yes": int(df["resolved_yes"].sum()),
        "pct_yes": float(df["resolved_yes"].mean()),
        "logit_coef": float(lr_result["coef"]),
        "logit_intercept": float(lr_result["intercept"]),
        "brier_model": float(lr_result["brier_model"]),
        "brier_baseline": float(lr_result["brier_baseline"]),
        "mc_base": mc_summary,
        "mc_longshot": mc_longshot,
    }
    with open(os.path.join(RES_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("  Done. All outputs written to ./figures/ and ./results/")
    print("="*60)

    return df, cal, lr_result, returns, sens_t, sens_k, cat_sens


if __name__ == "__main__":
    main()
