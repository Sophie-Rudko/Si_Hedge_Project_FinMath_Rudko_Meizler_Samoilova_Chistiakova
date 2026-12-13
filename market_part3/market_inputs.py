from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

LIYA_ARCHIVE = "data/outputs_liya.zip"
RAW_ARCHIVE = "data/FinMath_MOEX_Team_Pack.zip"
PILOT_FILES = {"SiZ5": "si_z5.csv", "SiH6": "si_h6.csv"}
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
RAW_COLUMNS = ["family", "contract", "begin", *PRICE_COLUMNS, "ohlcv_source"]
GAP_COLUMNS = {"Фьючерс": "family", "Дата МСК": "date_msk", "Время МСК": "hhmm"}
WINDOW_START = "10:00"
WINDOW_END = "13:59"
WINDOW_MINUTES = 240
YEAR_MINUTES = 252 * WINDOW_MINUTES
PAYOFF_MINUTE = 235
VOL_WINDOW = 60

def require_file(path):
    if not path.is_file():
        raise FileNotFoundError("Place " + path.name + " in " + str(path.parent) + " before running this section.")
    return path

def require_columns(table, columns, label):
    missing = [column for column in columns if column not in table]
    if missing:
        raise ValueError(label + " is missing: " + ", ".join(missing) + ".")

def open_member(archive, member):
    if member not in archive.namelist():
        raise FileNotFoundError(str(archive.filename) + " does not contain " + member + ".")
    return archive.open(member)

def read_liya_table(filename, folder=".", liya_archive=LIYA_ARCHIVE):
    path = require_file(Path(folder) / liya_archive)
    member = "outputs/" + filename
    with ZipFile(path) as archive, open_member(archive, member) as file:
        table = pd.read_csv(file)
    table.attrs["source"] = str(path) + " / " + member
    return table

def install_market_inputs(folder=".", module_dir="market_part3", liya_archive=LIYA_ARCHIVE):
    folder = Path(folder)
    path = require_file(folder / liya_archive)
    dealer_file = require_file(folder / "results" / "pilot" / "dealer_rules.py")
    require_file(folder / "results" / "pilot" / "dealer_profiles.csv")
    with ZipFile(path) as archive, open_member(archive, "outputs/background_agents.py") as file:
        background_source = file.read()
    dealer_source = dealer_file.read_bytes()
    target = folder / module_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "background_agents.py").write_bytes(background_source)
    (target / "dealer_rules.py").write_bytes(dealer_source)
    return target

def read_raw_inputs(folder, raw_archive):
    data_folder = folder / "data"
    raw_path = data_folder / "Si_1m.csv"
    roll_path = data_folder / "rollover_trades.csv"
    gap_path = data_folder / "futures_missing_minutes_in_scope_msk.csv"
    archive_path = folder / raw_archive if raw_archive is not None else None
    if archive_path is not None and archive_path.is_file():
        with ZipFile(archive_path) as archive:
            names = archive.namelist()
            with open_member(archive, "data/Si_1m.csv") as file:
                raw = pd.read_csv(file, usecols=RAW_COLUMNS)
            roll = None
            if "data/rollover_trades.csv" in names:
                with archive.open("data/rollover_trades.csv") as file:
                    roll = pd.read_csv(file)
            gaps = None
            if "data/futures_missing_minutes_in_scope_msk.csv" in names:
                with archive.open("data/futures_missing_minutes_in_scope_msk.csv") as file:
                    gaps = pd.read_csv(file, usecols=list(GAP_COLUMNS))
        return raw, roll, gaps, str(archive_path) + " / data/Si_1m.csv"
    if not raw_path.is_file():
        if archive_path is None:
            require_file(raw_path)
        raise FileNotFoundError("Place " + archive_path.name + " or data/Si_1m.csv in " + str(folder) + ".")
    raw = pd.read_csv(raw_path, usecols=RAW_COLUMNS)
    roll = pd.read_csv(roll_path) if roll_path.is_file() else None
    gaps = pd.read_csv(gap_path, usecols=list(GAP_COLUMNS)) if gap_path.is_file() else None
    return raw, roll, gaps, str(raw_path)

def parameter_value(parameters, name):
    values = parameters.loc[parameters["name"].eq(name), "value"]
    if len(values) != 1 or values.isna().any():
        raise ValueError("Expected one value for " + name + " in params_liya.csv.")
    return values.iloc[0]

def check_roll_and_gaps(contract, start, end, roll, gaps):
    if roll is not None:
        require_columns(roll, ["family", "new_contract", "old_contract", "roll_date", "previous_date"], "rollover_trades.csv")
        si = roll.loc[roll["family"].eq("Si")]
        incoming = si.loc[si["new_contract"].eq(contract), "roll_date"]
        outgoing = si.loc[si["old_contract"].eq(contract), "previous_date"]
        if len(incoming) != 1 or len(outgoing) != 1:
            raise ValueError("Expected one incoming and one outgoing roll for " + contract + ".")
        first = (pd.Timestamp(incoming.iloc[0]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if first != start or outgoing.iloc[0] != end:
            raise ValueError("The rollover dates do not match the selected period for " + contract + ".")
    if gaps is not None:
        gaps = gaps.rename(columns=GAP_COLUMNS)
        in_dates = gaps["date_msk"].between(start, end)
        in_window = gaps["hhmm"].between(WINDOW_START, WINDOW_END)
        if (gaps["family"].eq("Si") & in_dates & in_window).any():
            raise ValueError("The gap list records missing minutes in the " + contract + " window.")

def audit_candles(raw, prepared, contract, start, end, eligible_days):
    prices = ["begin_msk", "date_msk", "hhmm", "minute_of_window", *PRICE_COLUMNS]
    measures = ["ret", "vol_1m", "vol_annual", "n_ret_hist", "vol_missing",
                "is_check", "min_to_payoff", "years_to_payoff", "pilot_eligible"]
    require_columns(prepared, ["contract", *prices, *measures], contract)

    in_dates = raw["date_msk"].between(start, end)
    period = raw.loc[raw["contract"].eq(contract) & in_dates].sort_values("begin_msk")
    if period.empty or not period["ohlcv_source"].eq("MOEX ISS").all():
        raise ValueError("Expected MOEX ISS candles for " + contract + " in the selected period.")
    if period["begin_msk"].duplicated().any():
        raise ValueError("The raw candles contain duplicate times for " + contract + ".")

    in_window = period["hhmm"].between(WINDOW_START, WINDOW_END)
    window = period.loc[in_window].reset_index(drop=True)
    days = period["date_msk"].nunique()
    minute_groups = window.groupby("date_msk")["minute_of_window"].agg(list)
    if len(minute_groups) != days or any(minutes != list(range(WINDOW_MINUTES)) for minutes in minute_groups):
        raise ValueError("An observed session has missing minutes in the " + contract + " window.")
    if window["begin_msk"].dt.second.ne(0).any() or window["begin_msk"].dt.microsecond.ne(0).any():
        raise ValueError("The " + contract + " candle starts must be on whole minutes.")
    numeric = window[PRICE_COLUMNS].to_numpy(dtype=float)
    low = window["low"]
    high = window["high"]
    if not np.isfinite(numeric).all() or (numeric <= 0).any() or (numeric % 1 != 0).any():
        raise ValueError("The " + contract + " window contains invalid prices or volumes.")
    if (low > window[["open", "close"]].min(axis=1)).any() or (high < window[["open", "close"]].max(axis=1)).any():
        raise ValueError("The high and low do not contain the open and close for " + contract + ".")

    prepared = prepared.copy()
    prepared["begin_msk"] = pd.to_datetime(prepared["begin_msk"], utc=True).dt.tz_convert("Europe/Moscow")
    if not prepared["contract"].eq(contract).all():
        raise ValueError("The prepared CSV contains another contract besides " + contract + ".")
    pd.testing.assert_frame_equal(
        window[prices], prepared[prices].reset_index(drop=True), check_dtype=False, check_exact=True,
        obj=contract + " raw and prepared candles",
    )

    minute = window["minute_of_window"]
    time_left = (PAYOFF_MINUTE - minute).clip(lower=0)
    checks = minute.lt(PAYOFF_MINUTE) & minute.mod(5).eq(0)
    if not prepared["is_check"].eq(checks).all() or not prepared["min_to_payoff"].eq(time_left).all():
        raise ValueError("The hedge schedule or payoff minutes disagree for " + contract + ".")
    np.testing.assert_allclose(prepared["years_to_payoff"], time_left / YEAR_MINUTES, rtol=0, atol=1e-12)

    returns = np.log(window["close"]).groupby(window["date_msk"]).diff()
    observed = returns.dropna()
    vol_1m = observed.rolling(VOL_WINDOW).std(ddof=1).reindex(window.index).ffill()
    n_returns = returns.notna().cumsum().clip(upper=VOL_WINDOW)
    if not prepared["n_ret_hist"].eq(n_returns).all() or not prepared["vol_missing"].eq(vol_1m.isna()).all():
        raise ValueError("The number of available returns or the volatility flags disagree for " + contract + ".")
    np.testing.assert_allclose(prepared["ret"], returns, rtol=0, atol=1e-14)
    np.testing.assert_allclose(prepared["vol_1m"], vol_1m, rtol=0, atol=1e-14)
    np.testing.assert_allclose(prepared["vol_annual"], vol_1m * np.sqrt(YEAR_MINUTES), rtol=0, atol=1e-12)

    issue_ready = vol_1m[minute.eq(0)].notna()
    issue_dates = window.loc[issue_ready.index[issue_ready], "date_msk"]
    if len(issue_dates) != eligible_days or not prepared["pilot_eligible"].eq(window["date_msk"].isin(issue_dates)).all():
        raise ValueError("The days eligible for the historical pilot disagree for " + contract + ".")
    five_minute = window.loc[minute.mod(5).eq(4)]
    five_minute_returns = np.log(five_minute["close"]).groupby(five_minute["date_msk"]).diff()
    return {
        "contract": contract,
        "first_date": window["date_msk"].iloc[0],
        "last_date": window["date_msk"].iloc[-1],
        "all_hours_bars": len(period),
        "sessions": days,
        "window_bars": len(window),
        "missing_window_minutes": 0,
        "eligible_sessions": len(issue_dates),
        "median_close_rub": window["close"].median(),
        "median_volume_lots": window["volume"].median(),
        "news_vol_1m": five_minute_returns.std(ddof=1) / np.sqrt(5),
        "opening_vol_annual": vol_1m[minute.eq(0)].median() * np.sqrt(YEAR_MINUTES),
    }

def check_market_fact_inputs(folder=".", liya_archive=LIYA_ARCHIVE):
    profile = read_liya_table("intraday_profile.csv", folder, liya_archive)
    require_columns(profile, ["contract", "minute_of_window", "hhmm", "rel_abs_ret", "rel_volume"], "intraday_profile.csv")
    expected_minutes = list(range(WINDOW_MINUTES))
    facts = read_liya_table("stylized_facts_real.csv", folder, liya_archive)
    history = read_liya_table("historical_facts_20_sessions.csv", folder, liya_archive)
    keys = ["contract", "fact", "statistic", "freq_min", "lag", "transform"]
    for table, filename in [(facts, "stylized_facts_real.csv"), (history, "historical_facts_20_sessions.csv")]:
        require_columns(table, [*keys, "estimate", "n", "volume_transform"], filename)
    require_columns(history, ["first_date", "last_date"], "historical_facts_20_sessions.csv")
    for contract in PILOT_FILES:
        minutes = profile.loc[profile["contract"].eq(contract), "minute_of_window"]
        if sorted(minutes.tolist()) != expected_minutes:
            raise ValueError("The intraday profile must cover all window minutes for " + contract + ".")
        rows = facts.loc[facts["contract"].eq(contract)]
        windows = history.loc[history["contract"].eq(contract)]
        if rows.empty or windows.empty or rows.duplicated(keys).any():
            raise ValueError("The historical market facts are missing or duplicated for " + contract + ".")
        if set(rows["freq_min"]) != {1, 5, 15} or rows["fact"].nunique() != 5:
            raise ValueError("Expected five groups of market facts at one, five and fifteen minutes for " + contract + ".")
        for table in (rows, windows):
            selected = table["freq_min"].eq(1) & table["statistic"].eq("ACF(|r|)")
            selected &= table["transform"].eq("deseasonalized")
            lags = set(table.loc[selected & table["estimate"].notna(), "lag"])
            if not {5, 20}.issubset(lags):
                raise ValueError("The historical facts must include deseasonalized lags 5 and 20 for " + contract + ".")

def load_market_inputs(folder=".", liya_archive=LIYA_ARCHIVE, raw_archive=RAW_ARCHIVE):
    folder = Path(folder)
    require_file(folder / "results" / "pilot" / "dealer_rules.py")
    dealer_file = require_file(folder / "results" / "pilot" / "dealer_profiles.csv")
    profiles = pd.read_csv(dealer_file)
    require_columns(profiles, ["profile", "mode", "subtype", "dealers", "tolerance_ticks"], "dealer_profiles.csv")
    profiles = profiles.sort_values("profile").reset_index(drop=True)
    if (profiles["profile"].tolist() != ["A1", "A2", "B1", "B2"]
        or profiles["mode"].tolist() != ["A", "A", "B", "B"]
        or profiles["subtype"].tolist() != [1, 2, 1, 2]
        or profiles["dealers"].tolist() != [7, 5, 5, 3]
        or profiles["tolerance_ticks"].tolist() != [0, 1, 2, 3]):
        raise ValueError("Expected the four agreed dealer profiles, counts and price limits in dealer_profiles.csv.")
    profiles.attrs["source"] = str(dealer_file)
    parameters = read_liya_table("params_liya.csv", folder, liya_archive)
    require_columns(parameters, ["block", "name", "value", "unit", "status", "source"], "params_liya.csv")
    integrity_member = "outputs/integrity_checks.csv"
    with ZipFile(folder / liya_archive) as archive:
        saved_integrity_checked = integrity_member in archive.namelist()
        if saved_integrity_checked:
            with archive.open(integrity_member) as file:
                integrity = pd.read_csv(file)
            require_columns(integrity, ["contract", "check", "violations"], "integrity_checks.csv")
            if set(integrity["contract"]) != set(PILOT_FILES) or not integrity["violations"].eq(0).all():
                raise ValueError("The saved candle integrity checks report missing results or violations.")
    check_market_fact_inputs(folder, liya_archive)

    raw, roll, gaps, raw_source = read_raw_inputs(folder, raw_archive)
    raw = raw.loc[raw["family"].eq("Si") & raw["contract"].isin(PILOT_FILES)].copy()
    raw["begin_msk"] = pd.to_datetime(raw["begin"], utc=True).dt.tz_convert("Europe/Moscow")
    raw["date_msk"] = raw["begin_msk"].dt.strftime("%Y-%m-%d")
    raw["hhmm"] = raw["begin_msk"].dt.strftime("%H:%M")
    raw["minute_of_window"] = raw["begin_msk"].dt.hour * 60 + raw["begin_msk"].dt.minute - 600
    rows = []
    for contract, filename in PILOT_FILES.items():
        dates = parameter_value(parameters, contract + "_dates")
        start, end = dates.split(" to ")
        eligible = int(parameter_value(parameters, contract + "_pilot_days"))
        check_roll_and_gaps(contract, start, end, roll, gaps)
        prepared = read_liya_table(filename, folder, liya_archive)
        row = audit_candles(raw, prepared, contract, start, end, eligible)
        row["raw_source"] = raw_source
        row["prepared_source"] = prepared.attrs["source"]
        row["rollover_checked"] = roll is not None
        row["gap_list_checked"] = gaps is not None
        row["saved_integrity_checked"] = saved_integrity_checked
        rows.append(row)

    audit = pd.DataFrame(rows)
    z5 = audit.loc[audit["contract"].eq("SiZ5")].iloc[0]
    expected = [z5["median_close_rub"], z5["news_vol_1m"], z5["opening_vol_annual"]]
    names = ["V0", "sigma_V", "opening_vol_SiZ5_median"]
    recorded = [float(parameter_value(parameters, name)) for name in names]
    np.testing.assert_allclose(expected, recorded, rtol=0, atol=1e-12, err_msg="SiZ5 starting parameters disagree with the reconciled candles.")
    warmup = float(parameter_value(parameters, "market_warmup_opening_vol"))
    if warmup != round(z5["opening_vol_annual"], 4):
        raise ValueError("The configured warm-up volatility differs from the rounded SiZ5 opening median.")
    return audit, parameters, profiles
