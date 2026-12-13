import numpy as np
import pandas as pd

MIN_DAY = 240
bootstrap_runs = 2000
bootstrap_seed = 20261203

def model_minutes(minutes, label="model"):
    if "seed" in minutes and minutes["seed"].nunique() > 1:
        raise ValueError("Pass one simulation run at a time.")
    cols = ["session", "minute_of_window", "mark", "volume"]
    data = minutes.loc[minutes["measured"].eq(True), cols].copy()
    if data.empty:
        raise ValueError("No measured minutes in this run.")
    if data.duplicated(["session", "minute_of_window"]).any():
        raise ValueError("Expected one row per minute in each measured session.")
    if not data["minute_of_window"].isin(range(MIN_DAY)).all():
        raise ValueError("Minute numbers must run from 0 to 239.")
    data = data.rename(columns={"session": "date_msk", "mark": "close"})
    data["contract"] = label
    return data.sort_values(["date_msk", "minute_of_window"])

def market_returns(minutes, freq):
    if "measured" in minutes:
        minutes = minutes.loc[minutes["measured"].eq(True)]
    day_cols = ["contract", "date_msk"]
    slots = range(MIN_DAY)
    close = minutes.pivot(index=day_cols, columns="minute_of_window", values="close")
    volume = minutes.pivot(index=day_cols, columns="minute_of_window", values="volume")
    close = close.reindex(columns=slots).to_numpy(dtype=float)
    volume = volume.reindex(columns=slots).to_numpy(dtype=float)
    close = np.where(np.isfinite(close) & (close > 0), close, np.nan)
    volume = np.where(np.isfinite(volume) & (volume >= 0), volume, np.nan)

    bars_per_day = MIN_DAY // freq
    close = close.reshape(-1, bars_per_day, freq)
    volume = volume.reshape(-1, bars_per_day, freq)
    bar_close = np.where(np.isfinite(close).all(axis=2), close[:, :, -1], np.nan)
    bar_volume = volume.sum(axis=2)
    log_close = np.log(bar_close)
    returns = np.full(bar_close.shape, np.nan)
    returns[:, 1:] = np.diff(log_close, axis=1)
    return returns, bar_volume

def cross_stats(x, y, lag):
    left, right = (x[:, :-lag], y[:, lag:]) if lag else (x, y)
    both = np.isfinite(left) & np.isfinite(right)
    left = np.where(both, left, 0)
    right = np.where(both, right, 0)
    return np.column_stack([
        np.isfinite(x).sum(axis=1), np.nansum(x, axis=1), np.nansum(x ** 2, axis=1),
        np.isfinite(y).sum(axis=1), np.nansum(y, axis=1), np.nansum(y ** 2, axis=1),
        (left * right).sum(axis=1), left.sum(axis=1), right.sum(axis=1), both.sum(axis=1),
    ])

def cross_corr(weights, daily_stats):
    nx, sx, sxx, ny, sy, syy, prod, left_sum, right_sum, pairs = (weights @ daily_stats).T
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_x, mean_y = sx / nx, sy / ny
        var_x, var_y = sxx / nx - mean_x ** 2, syy / ny - mean_y ** 2
        cov = (prod - mean_y * left_sum - mean_x * right_sum + mean_x * mean_y * pairs) / pairs
        tol = 16 * np.finfo(float).eps
        valid = (pairs > 0) & (var_x > tol * sxx / nx) & (var_y > tol * syy / ny)
        corr = np.full(pairs.shape, np.nan)
        corr[valid] = cov[valid] / np.sqrt(var_x[valid] * var_y[valid])
    return corr, pairs

def pearson_kurtosis(weights, returns):
    daily_stats = np.column_stack([
        np.isfinite(returns).sum(axis=1),
        np.nansum(returns, axis=1),
        np.nansum(returns ** 2, axis=1),
        np.nansum(returns ** 3, axis=1),
        np.nansum(returns ** 4, axis=1),
    ])
    count, sum_1, sum_2, sum_3, sum_4 = (weights @ daily_stats).T
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sum_1 / count
        second, third, fourth = sum_2 / count, sum_3 / count, sum_4 / count
        variance = second - mean ** 2
        moment_4 = fourth - 4 * mean * third + 6 * mean ** 2 * second - 3 * mean ** 4
        valid = (count > 1) & (variance > 16 * np.finfo(float).eps * second)
        kurtosis = np.full(count.shape, np.nan)
        kurtosis[valid] = moment_4[valid] / variance[valid] ** 2
    return kurtosis, count

def calculate_market_facts(minutes, resamples=bootstrap_runs, seed=bootstrap_seed):
    if "measured" in minutes:
        minutes = minutes.loc[minutes["measured"].eq(True)]
    bootstrap_rng = np.random.default_rng(seed)
    lags = {1: [1, 2, 3, 4, 5, 10, 15, 20, 30, 60], 5: [1, 2, 3, 4, 5, 6, 12], 15: [1, 2, 3, 4]}
    rows, qq_returns = [], {}

    def add_fact(fact, statistic, lag, transform, values, counts):
        sample = values[1:]
        sample = sample[np.isfinite(sample)]
        lo, hi = np.percentile(sample, [2.5, 97.5]) if len(sample) else (np.nan, np.nan)
        count = int(counts[0])
        iid_band = 1.96 / np.sqrt(count) if count and statistic.startswith(("ACF", "corr")) else np.nan
        rows.append(dict(
            contract=contract, fact=fact, statistic=statistic, freq_min=freq,
            lag=lag, transform=transform, estimate=values[0], ci_lo=lo, ci_hi=hi,
            n=count, iid_band_95=iid_band,
        ))

    for contract, candles in minutes.groupby("contract", sort=False):
        for freq in lags:
            returns, volume = market_returns(candles, freq)
            days = len(returns)
            draws = bootstrap_rng.multinomial(days, np.full(days, 1 / days), size=resamples)
            bootstrap_weights = np.vstack([np.ones(days), draws])
            abs_ret = np.abs(returns)
            mean_abs_ret = pd.DataFrame(abs_ret).mean().to_numpy()
            abs_ret_adjusted = np.divide(
                abs_ret, mean_abs_ret, out=np.full(abs_ret.shape, np.nan), where=mean_abs_ret > 0,
            )
            log_volume = np.log1p(np.where(np.isfinite(returns), volume, np.nan))
            log_volume_adjusted = log_volume - pd.DataFrame(log_volume).mean().to_numpy()

            values, counts = pearson_kurtosis(bootstrap_weights, returns)
            add_fact("1 heavy tails", "kurtosis (Pearson, normal=3)", 0, "r", values, counts)
            qq_returns[contract, freq] = returns[np.isfinite(returns)]
            comparisons = [
                ("2 linear predictability", "ACF(r)", "r", returns, returns),
                ("3 volatility clustering", "ACF(|r|)", "raw", abs_ret, abs_ret),
                ("3 volatility clustering", "ACF(|r|)", "deseasonalized", abs_ret_adjusted, abs_ret_adjusted),
                ("4 leverage", "corr(r_t, |r_t+h|)", "raw", returns, abs_ret),
                ("4 leverage", "corr(r_t, |r_t+h|)", "deseasonalized", returns, abs_ret_adjusted),
                ("5 volume clustering", "ACF(log volume)", "raw", log_volume, log_volume),
                ("5 volume clustering", "ACF(log volume)", "deseasonalized", log_volume_adjusted, log_volume_adjusted),
            ]
            for lag in lags[freq]:
                for fact, statistic, transform, x, y in comparisons:
                    values, counts = cross_corr(bootstrap_weights, cross_stats(x, y, lag))
                    add_fact(fact, statistic, lag, transform, values, counts)
            for transform, x, y in [
                ("raw", log_volume, abs_ret), ("deseasonalized", log_volume_adjusted, abs_ret_adjusted),
            ]:
                values, counts = cross_corr(bootstrap_weights, cross_stats(x, y, 0))
                add_fact("5 volume clustering", "corr(log volume_t, |r_t|)", 0, transform, values, counts)

    facts = pd.DataFrame(rows, columns=[
        "contract", "fact", "statistic", "freq_min", "lag", "transform",
        "estimate", "ci_lo", "ci_hi", "n", "iid_band_95",
    ])
    facts["significant_95"] = (facts["ci_lo"] > 0) | (facts["ci_hi"] < 0)
    kurtosis_rows = facts["statistic"] == "kurtosis (Pearson, normal=3)"
    facts.loc[kurtosis_rows, "significant_95"] = facts.loc[kurtosis_rows, "ci_lo"] > 3
    facts["volume_transform"] = ""
    facts.loc[facts["fact"].eq("5 volume clustering"), "volume_transform"] = "log1p"
    return facts, qq_returns
