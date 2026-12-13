from math import sqrt

import numpy as np
import pandas as pd

from facts_shared import MIN_DAY, calculate_market_facts, market_returns, model_minutes


def annual_volatility_5m(candles):
    if candles["contract"].nunique() != 1:
        raise ValueError("Pass one historical contract or one simulation at a time.")
    returns, _ = market_returns(candles, 5)
    returns = returns[np.isfinite(returns)]
    if len(returns) < 2:
        return np.nan
    return float(returns.std(ddof=1) * sqrt(252 * MIN_DAY / 5) * 100)


def market_diagnostics(result):
    minutes = result.minutes.loc[result.minutes["measured"].eq(True)].copy()
    market_candles = model_minutes(minutes, label="Market mark")
    market_facts, qq_returns = calculate_market_facts(market_candles, resamples=0)

    news_minutes = minutes.assign(mark=minutes["fair_value"], volume=np.nan)
    news_candles = model_minutes(news_minutes, label="Fundamental price")
    news_facts, _ = calculate_market_facts(news_candles, resamples=0)

    row = (
        market_facts["statistic"].eq("ACF(|r|)")
        & market_facts["freq_min"].eq(1)
        & market_facts["lag"].eq(1)
        & market_facts["transform"].eq("deseasonalized")
    )
    sources = minutes["mark_source"].value_counts(normalize=True)
    summary = {
        "market_volatility_5m_pct": annual_volatility_5m(market_candles),
        "news_volatility_5m_pct": annual_volatility_5m(news_candles),
        "market_abs_return_acf_1": float(market_facts.loc[row, "estimate"].iloc[0]),
        "news_abs_return_acf_1": float(news_facts.loc[row, "estimate"].iloc[0]),
        "mean_spread_rub": float((minutes["best_ask"] - minutes["best_bid"]).mean()),
        "mean_volume_lots_per_minute": float(minutes["volume"].mean()),
        "orders_submitted": int(result.profiles["orders_submitted"].sum()),
        "trade_mark_share": float(sources.get("trade", 0)),
        "mid_mark_share": float(sources.get("mid", 0)),
        "carry_mark_share": float(sources.get("carry", 0)),
    }
    return summary, market_facts, qq_returns


def compare_trend(run_market, seed=37, warmup_sessions=1, measured_sessions=2):
    settings = {"warmup_sessions": warmup_sessions, "measured_sessions": measured_sessions}
    baseline = run_market(seed, "full", 1.0, 1.0, trend_enabled=True, **settings)
    control = run_market(seed, "full", 1.0, 1.0, trend_enabled=False, **settings)

    common = ["session", "minute_of_window", "measured", "fair_value", "first_dealer_id"]
    pd.testing.assert_frame_equal(baseline.minutes[common], control.minutes[common], check_exact=True)

    baseline_stats, _, _ = market_diagnostics(baseline)
    control_stats, _, _ = market_diagnostics(control)
    table = pd.DataFrame([baseline_stats, control_stats], index=["Trend enabled", "Direction randomized"])
    table.loc["Difference: enabled minus randomized"] = table.iloc[0] - table.iloc[1]
    return table


def control_minutes(distribution, sessions, minute_vol, seed):
    if sessions < 1 or minute_vol <= 0 or not np.isfinite(minute_vol):
        raise ValueError("Use at least one session and positive finite minute volatility.")
    rng = np.random.default_rng(seed)
    size = (sessions, MIN_DAY - 1)
    if distribution == "Gaussian":
        returns = rng.standard_normal(size)
    elif distribution == "Student-t3":
        returns = rng.standard_t(3, size=size) / sqrt(3)
    else:
        raise ValueError("Choose Gaussian or Student-t3.")

    log_prices = np.column_stack([np.zeros(sessions), np.cumsum(returns * minute_vol, axis=1)])
    return pd.DataFrame({
        "contract": distribution,
        "date_msk": np.repeat(np.arange(sessions), MIN_DAY),
        "minute_of_window": np.tile(np.arange(MIN_DAY), sessions),
        "close": (100 * np.exp(log_prices)).ravel(),
        "volume": np.nan,
    })
