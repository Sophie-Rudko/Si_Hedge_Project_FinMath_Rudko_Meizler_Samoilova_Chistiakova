from math import erf, erfc, floor, fsum, isfinite, log, sqrt
from numbers import Integral, Real

DEALER_PROFILE_COUNTS = {'A1': 7, 'A2': 5, 'B1': 5, 'B2': 3}

DEALER_PRICE_TOLERANCE = {'A1': 0, 'A2': 1, 'B1': 2, 'B2': 3}

LEGACY_PRICE_TOLERANCE = {'A': 1, 'B': 3}

def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(name + " must be a finite number.")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(name + " exceeds the numerical range.") from error
    if not isfinite(value):
        raise ValueError(name + " must be a finite number.")
    return value

def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(name + " must be an integer.")
    return int(value)

def black76_call(futures_price, strike, vol_annual, years_to_payoff):
    futures_price = _number(futures_price, "futures_price")
    strike = _number(strike, "strike")
    vol_annual = _number(vol_annual, "vol_annual")
    years_to_payoff = _number(years_to_payoff, "years_to_payoff")
    if min(futures_price, strike) <= 0 or min(vol_annual, years_to_payoff) < 0:
        raise ValueError("Prices must be positive, volatility and time nonnegative.")
    intrinsic = max(futures_price - strike, 0.0)
    vol_to_payoff = vol_annual * sqrt(years_to_payoff)
    if vol_to_payoff == 0:
        delta = 0.5 if futures_price == strike else float(futures_price > strike)
        return intrinsic, delta
    if not isfinite(vol_to_payoff):
        raise ValueError("Volatility times square root of time exceeds the numerical range.")

    ratio = futures_price / strike
    log_ratio = log(ratio) if 0 < ratio < float("inf") else log(futures_price) - log(strike)
    d1 = log_ratio / vol_to_payoff + vol_to_payoff / 2
    d2 = log_ratio / vol_to_payoff - vol_to_payoff / 2
    root_two = sqrt(2.0)
    delta = 0.5 * erfc(-d1 / root_two)
    if futures_price == strike:
        price = futures_price * erf(vol_to_payoff / (2 * root_two))
    else:
        price = futures_price * delta - strike * (0.5 * erfc(-d2 / root_two))
    return min(futures_price, max(intrinsic, price)), delta

def requested_lots(target, position, strategy, band=5, at_issue=False):
    target = _integer(target, "target")
    position = _integer(position, "position")
    band = _integer(band, "band")
    if strategy not in ("full", "threshold") or band < 0:
        raise ValueError("Use full or threshold and a nonnegative band in lots.")
    gap = target - position
    if at_issue or strategy == "full":
        return gap
    if gap > band:
        return gap - band
    if gap < -band:
        return gap + band
    return 0

def hedge_request(futures_price, strike, vol_annual, years_to_payoff, position, strategy,
                  n_calls=100, band=5, at_issue=False):
    n_calls = _integer(n_calls, "n_calls")
    if n_calls <= 0:
        raise ValueError("n_calls must be positive.")
    _, delta = black76_call(futures_price, strike, vol_annual, years_to_payoff)
    target = floor(_number(n_calls, "n_calls") * delta + 0.5)
    return target, requested_lots(target, position, strategy, band, at_issue)

def record_execution(position, request, fills, fee_bps, *, fixed_fee_per_lot=None):
    position = _integer(position, "position")
    request = _integer(request, "request")
    fee_bps = _number(fee_bps, "fee_bps")
    if fee_bps < 0:
        raise ValueError("fee_bps must be nonnegative.")
    if fixed_fee_per_lot is not None:
        fixed_fee_per_lot = _number(fixed_fee_per_lot, "fixed_fee_per_lot")
        if fixed_fee_per_lot < 0 or fee_bps != 0:
            raise ValueError("A fixed fee requires a nonnegative tariff and zero fee_bps.")

    side = 1 if request > 0 else -1
    trades = []
    filled = 0
    for qty, price in fills:
        qty = _integer(qty, "fill quantity")
        price = _number(price, "fill price")
        if qty <= 0 or price <= 0:
            raise ValueError("Fill size and fill price must be positive.")
        filled += qty
        if filled > abs(request):
            raise ValueError("Fills exceed the requested number of lots.")
        unit_fee = fixed_fee_per_lot if fixed_fee_per_lot is not None else price * (fee_bps / 10_000)
        fee = _number(_number(qty, "fill quantity") * unit_fee, "fill fee")
        trades.append({"signed_qty": side * qty, "price": price, "fee": fee})
    return position + side * filled, trades

def futures_result(trades, mark_price):
    mark_price = _number(mark_price, "mark_price")
    if mark_price <= 0:
        raise ValueError("mark_price must be positive.")
    profits, fees = [], []
    for trade in trades:
        qty = _integer(trade["signed_qty"], "signed fill quantity")
        price = _number(trade["price"], "fill price")
        fee = _number(trade["fee"], "fill fee")
        if qty == 0 or price <= 0 or fee < 0:
            raise ValueError("Each trade requires nonzero lots, a positive price and a nonnegative fee.")
        profits.append(_number(_number(qty, "signed fill quantity") * (mark_price - price), "fill P&L"))
        fees.append(fee)
    gross = fsum(profits)
    total_fees = fsum(fees)
    return gross, total_fees, _number(gross - total_fees, "net futures P&L")

def settle_closed_book(n_calls, premium_per_call, strike, expiry_price, trades):
    n_calls = _integer(n_calls, "n_calls")
    premium_per_call = _number(premium_per_call, "premium_per_call")
    strike = _number(strike, "strike")
    expiry_price = _number(expiry_price, "expiry_price")
    if n_calls <= 0 or premium_per_call < 0 or min(strike, expiry_price) <= 0:
        raise ValueError("Check the book size, premium and settlement prices.")
    trades = list(trades)
    if sum(_integer(trade["signed_qty"], "signed fill quantity") for trade in trades) != 0:
        raise ValueError("Close the futures position before settling the book.")

    premium_received = _number(_number(n_calls, "n_calls") * premium_per_call, "premium received")
    option_payoff = _number(_number(n_calls, "n_calls") * max(expiry_price - strike, 0), "option payoff")
    gross_pnl, fees, net_pnl = futures_result(trades, mark_price=expiry_price)
    hedging_error = fsum([premium_received, net_pnl, -option_payoff])
    return {
        "premium_received_rub": premium_received,
        "gross_futures_pnl_rub": gross_pnl,
        "option_payoff_rub": option_payoff,
        "fees_rub": fees,
        "hedging_error_rub": hedging_error,
    }

def make_dealer_order(t, agent_id, profile, request, best_bid, best_ask, reason="rebalance"):
    if profile in DEALER_PRICE_TOLERANCE:
        ticks = DEALER_PRICE_TOLERANCE[profile]
    elif profile in LEGACY_PRICE_TOLERANCE:
        ticks = LEGACY_PRICE_TOLERANCE[profile]
    else:
        raise ValueError("Unknown dealer execution profile.")
    request = _integer(request, "request")
    if request == 0:
        return None
    side = 1 if request > 0 else -1
    opposite_quote = best_ask if side > 0 else best_bid
    if opposite_quote is None:
        return None
    opposite_quote = _number(opposite_quote, "opposite quote")
    if opposite_quote <= 0 or not opposite_quote.is_integer():
        raise ValueError("A Si quote must be a positive whole number of ticks.")
    limit_price = max(1, int(opposite_quote) + side * ticks)
    return {
        "t": t, "agent_id": agent_id, "side": side, "qty": abs(request),
        "limit_price": limit_price, "tif": "IOC", "expire_t": None,
        "agent_type": "option_dealer", "profile": profile, "reason": reason,
    }

def terminal_reserve(position, mark_price, fee_bps, adverse_ticks=3, tick_size=1.0):
    position = _integer(position, "position")
    mark_price = _number(mark_price, "mark_price")
    fee_bps = _number(fee_bps, "fee_bps")
    adverse_ticks = _integer(adverse_ticks, "adverse_ticks")
    tick_size = _number(tick_size, "tick_size")
    if tick_size <= 0 or mark_price < tick_size or fee_bps < 0 or adverse_ticks < 0:
        raise ValueError("Check the terminal mark, price tick, adverse ticks and fee rate.")
    lots = abs(position)
    price, slippage, fee = None, 0.0, 0.0
    if lots:
        direction = 1 if position > 0 else -1
        offset = _number(_number(adverse_ticks, "adverse_ticks") * tick_size, "reserve offset")
        price = _number(max(tick_size, mark_price - direction * offset), "reserve price")
        slippage = _number(_number(lots, "reserve lots") * abs(mark_price - price), "reserve slippage")
        fee = _number(_number(lots, "reserve lots") * (price * (fee_bps / 10_000)), "reserve fee")
    return {
        "reserve_lots": lots, "reserve_price": price, "reserve_slippage_rub": slippage,
        "reserve_fee_rub": fee, "reserve_cost_rub": _number(slippage + fee, "reserve cost"),
    }

def garch_forecast(omega, alpha, beta):
    for value in (omega, alpha, beta):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError("GARCH parameters must be finite numbers.")
    omega, alpha, beta = float(omega), float(alpha), float(beta)
    persistence = alpha + beta
    if omega <= 0 or alpha < 0 or beta < 0 or persistence >= 1:
        raise ValueError("Require omega > 0, alpha and beta >= 0, and alpha + beta < 1.")

    long_run = omega / (1 - persistence)
    if not isfinite(long_run):
        raise ValueError("The long-run variance must be finite.")

    def forecast(known_returns, min_to_payoff):
        if isinstance(min_to_payoff, bool) or not isinstance(min_to_payoff, Integral):
            raise ValueError("Use an integer number of remaining minutes.")
        if min_to_payoff <= 0:
            raise ValueError("The forecast horizon must be positive.")

        variance = long_run
        for r in known_returns:
            if isinstance(r, bool) or not isinstance(r, Real) or not isfinite(r):
                raise ValueError("Each observed one-minute return must be finite.")
            r = float(r)
            variance = omega + alpha * r * r + beta * variance

        total = 0.0
        for _ in range(min_to_payoff):
            total += variance
            variance = omega + persistence * variance

        annual_variance = total / min_to_payoff * (252 * 240)
        if not isfinite(annual_variance) or annual_variance <= 0:
            raise ValueError("The annualized variance must be positive and finite.")
        return sqrt(annual_variance)

    return forecast
