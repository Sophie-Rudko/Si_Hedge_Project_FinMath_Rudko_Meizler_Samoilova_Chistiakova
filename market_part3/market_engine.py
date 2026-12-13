from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from math import floor, fsum, isfinite, log, sqrt
from statistics import stdev
from typing import NamedTuple

import json
import numpy as np
import pandas as pd

import background_agents as ba
from dealer_rules import (
    DEALER_PRICE_TOLERANCE, DEALER_PROFILE_COUNTS, black76_call, futures_result,
    hedge_request, make_dealer_order, record_execution, terminal_reserve,
)
from market_parameters import START_PRICE, NEWS_VOL_1M, OPENING_VOL_ANNUAL

MINUTES = 240
PAYOFF_MINUTE = 235
CHECKS = range(0, PAYOFF_MINUTE, 5)
YEAR_MINUTES = 252 * MINUTES
DEPTHS = (0.50, 0.75, 1.00, 1.25, 1.50)
N_CALLS = 100
TERMINAL_TICKS = (1, 3, 5)
HFT_IMBALANCE = 0.60

class Touch(NamedTuple):
    bid: int | None
    bid_lots: int
    ask: int | None
    ask_lots: int

    @property
    def mid(self):
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        return None

    @property
    def imbalance(self):
        total = self.bid_lots + self.ask_lots
        return (self.bid_lots - self.ask_lots) / total if total else 0.0

@dataclass
class Resting:
    order: ba.Order
    lots: int

@dataclass(frozen=True)
class Fill:
    t: int
    taker_order_id: int
    maker_order_id: int
    taker: int
    maker: int
    buy: int
    sell: int
    lots: int
    price: int

@dataclass
class Execution:
    order_id: int
    fills: list[Fill]
    resting_lots: int
    cancelled_lots: int

    @property
    def filled_lots(self):
        return sum(f.lots for f in self.fills)

    @property
    def vwap(self):
        lots = self.filled_lots
        return sum(f.lots * f.price for f in self.fills) / lots if lots else None

class OrderBook:
    def __init__(self, trace=False):
        self.levels = {1: {}, -1: {}}
        self.live = {}
        self.by_agent = defaultdict(set)
        self.expiries = defaultdict(list)
        self.order_id = 0
        self.trace = trace
        self.cancellations = []

    def touch(self):
        bids, asks = self.levels[1], self.levels[-1]
        bid = max(bids, default=None)
        ask = min(asks, default=None)
        return Touch(bid, sum(r.lots for r in bids[bid].values()) if bid is not None else 0,
                     ask, sum(r.lots for r in asks[ask].values()) if ask is not None else 0)

    def remove(self, order_id):
        row = self.live.pop(order_id)
        side, price = row.order.side, row.order.limit_price
        queue = self.levels[side][price]
        del queue[order_id]
        if not queue:
            del self.levels[side][price]
        self.by_agent[row.order.agent_id].remove(order_id)
        return row

    def cancel(self, order_id, t, reason):
        if order_id in self.live:
            row = self.remove(order_id)
            if self.trace:
                self.cancellations.append(dict(
                    t=t, order_id=order_id, agent_id=row.order.agent_id,
                    side=row.order.side, price=row.order.limit_price, lots=row.lots,
                    reason=reason,
                ))
            return 1
        return 0

    def withdraw(self, agent_id, t, reason):
        ids = sorted(self.by_agent[agent_id])
        return sum(self.cancel(i, t, reason) for i in ids)

    def expire(self, t):
        for i in self.expiries.pop(t, []):
            self.cancel(i, t, "TTL")

    def clear(self, t):
        for i in list(self.live):
            self.cancel(i, t, "session_end")
        self.expiries.clear()

    def submit(self, order, *, passive=False):
        if order.side not in (-1, 1) or order.qty <= 0 or order.limit_price <= 0:
            raise ValueError("Invalid side, quantity or limit.")
        if order.tif not in ("IOC", "GTT"):
            raise ValueError("Unsupported time in force.")
        self.order_id += 1
        oid = self.order_id
        remaining = order.qty
        fills = []
        opposite = self.levels[-order.side]
        if not passive:
            for price in sorted(opposite, reverse=order.side < 0):
                if order.side * (price - order.limit_price) > 0 or remaining == 0:
                    break
                for maker_id, row in list(opposite[price].items()):
                    if row.order.agent_id == order.agent_id:
                        continue
                    qty = min(remaining, row.lots)
                    maker, taker = row.order.agent_id, order.agent_id
                    buy, sell = (taker, maker) if order.side == 1 else (maker, taker)
                    fills.append(Fill(order.t, oid, maker_id, taker, maker, buy, sell, qty, price))
                    remaining -= qty
                    row.lots -= qty
                    if row.lots == 0:
                        self.remove(maker_id)
                    if remaining == 0:
                        break

        best_opposite = (min if order.side == 1 else max)(opposite, default=None)
        can_rest = best_opposite is None or order.side * (best_opposite - order.limit_price) > 0
        resting = remaining if order.tif == "GTT" and can_rest else 0
        if resting:
            row = Resting(order, resting)
            self.levels[order.side].setdefault(order.limit_price, {})[oid] = row
            self.live[oid] = row
            self.by_agent[order.agent_id].add(oid)
            if order.expire_t is not None:
                self.expiries[order.expire_t].append(oid)
        return Execution(oid, fills, resting, remaining - resting)
@dataclass(frozen=True)
class Quoter:
    agent_id: int
    agent_type: str
    profile: str
    slot: int
    risk_limit: int
    distances: tuple[int, ...]
    base_lots: tuple[int, ...]

    @property
    def mode(self):
        return self.profile[0]

    @property
    def subtype(self):
        return int(self.profile[1])

def roster():
    provider_counts = {"A1": 7, "A2": 5, "B1": 5, "B2": 3}
    market_makers = []
    hft = []
    dealers = {}

    for profile, count in provider_counts.items():
        distances = (2, 4, 8) if profile[1] == "1" else (2, 5, 10)
        for i in range(count):
            slot = len(market_makers)
            market_makers.append(Quoter(60 + slot, "market_maker", profile, slot, 80, distances, (1, 2, 3)))
            hft.append(Quoter(80 + slot, "hft", profile, slot, 40, (0, 2), (1, 1)))

        for i in range(DEALER_PROFILE_COUNTS[profile]):
            dealers[100 + len(dealers)] = profile

    if len(dealers) != 20:
        raise ValueError("The market requires 20 option dealers.")
    return market_makers, hft, dealers

def depth_lots(base_lots, depth, rank, step):
    total = floor(20 * base_lots * depth + 0.5)
    equal_lots, extra_lots = divmod(total, 20)
    gets_extra = (rank + 5 * step) % 20 < extra_lots
    return equal_lots + int(gets_extra)

def maker_center(reference, position, profile):
    if profile[0] == "A":
        return reference
    shift = min(3, floor(abs(position) / 10 + 0.5))
    return reference - int(np.sign(position)) * shift

def hft_withdraw_side(touch):
    if touch.imbalance >= HFT_IMBALANCE:
        return -1
    if touch.imbalance <= -HFT_IMBALANCE:
        return 1
    return 0

def quote_prices(quoter, position, reference, signal, other):
    if quoter.agent_type == "market_maker":
        center = maker_center(reference, position, quoter.profile)
        closest = quoter.distances[0]
        widen = 0
        if other.ask is not None:
            widen = max(widen, center - closest - other.ask + 1)
        if other.bid is not None:
            widen = max(widen, other.bid + 1 - center - closest)
        return {
            1: [center - distance - widen for distance in quoter.distances],
            -1: [center + distance + widen for distance in quoter.distances],
        }

    bid = signal.bid if signal.bid is not None else reference - 1
    ask = signal.ask if signal.ask is not None else reference + 1
    if signal.bid is None:
        bid = min(bid, ask - 1)
    if signal.ask is None:
        ask = max(ask, bid + 1)
    if quoter.subtype == 2 and ask - bid >= 3:
        bid += 1
        ask -= 1

    if other.ask is not None:
        bid = min(bid, other.ask - 1)
    if other.bid is not None:
        ask = max(ask, other.bid + 1)
    return {
        1: [bid - distance for distance in quoter.distances],
        -1: [ask + distance for distance in quoter.distances],
    }
def terminal_result(book, position, expiry_price, closing_mark, fee_bps, default_ticks):
    if not all(isfinite(value) for value in (book.premium, book.strike, expiry_price)):
        raise ValueError("The premium, strike and payoff price must be finite.")
    if book.premium < 0 or book.strike <= 0 or expiry_price <= 0:
        raise ValueError("The premium must be nonnegative and both prices positive.")

    gross_at_mark, actual_fees, _ = futures_result(book.fills, closing_mark)
    if sum(trade["signed_qty"] for trade in book.fills) != position:
        raise ValueError("The remaining position must match the actual futures fills.")
    premium = N_CALLS * book.premium
    payoff = N_CALLS * max(expiry_price - book.strike, 0)

    alternatives = {}
    for ticks in dict.fromkeys((*TERMINAL_TICKS, default_ticks)):
        reserve = terminal_reserve(position, closing_mark, fee_bps, adverse_ticks=ticks)
        gross = gross_at_mark - reserve["reserve_slippage_rub"]
        reserve_fee = reserve["reserve_fee_rub"]
        fees = actual_fees + reserve_fee
        result = {
            "premium_received_rub": premium,
            "gross_futures_pnl_rub": gross,
            "option_payoff_rub": payoff,
            "fees_rub": fees,
            "hedging_error_rub": fsum([premium, gross, -payoff, -fees]),
        }
        alternatives[ticks] = (result, reserve["reserve_price"], reserve_fee)
    return alternatives

@dataclass
class DealerBook:
    strike: float
    premium: float
    fills: list
    requested_hedge_lots: int = 0
    filled_hedge_lots: int = 0
    liquidation_lots: int = 0
    fill_stats: dict = field(default_factory=dict)

@dataclass
class MarketResult:
    summary: dict
    minutes: pd.DataFrame
    dealer_expiries: pd.DataFrame
    profiles: pd.DataFrame
    agents: pd.DataFrame
    orders: pd.DataFrame
    trades: pd.DataFrame
    cancellations: pd.DataFrame
    dealer_checks: pd.DataFrame
def payoff_reference(last_trade_price, last_trade_t, step, mark):
    if last_trade_t is not None and step // MINUTES == last_trade_t // MINUTES:
        return last_trade_price, step - last_trade_t, "last_trade"
    return mark, None, "mark_no_trade"

class Market:
    def __init__(self, seed, fee_bps, depth, full_log, fundamental_sensitivity=False):
        self.fee_bps = fee_bps
        self.depth = depth
        self.full_log = full_log
        self.book = OrderBook(trace=full_log)
        self.background = ba.make_background_agents(seed, fundamental_sensitivity=fundamental_sensitivity)
        self.mm, self.hft, self.dealers = roster()
        self.ids = [(a.agent_type, a.profile) for a in self.background + self.mm + self.hft]
        self.ids += [("option_dealer", profile) for profile in self.dealers.values()]
        rank_rng = np.random.default_rng(np.random.SeedSequence([seed, 43]))
        self.quote_ranks = {"market_maker": rank_rng.permutation(20), "hft": rank_rng.permutation(20)}
        self.positions = [0] * len(self.ids)
        self.trade_cash = [0.0] * len(self.ids)
        self.fees = [0.0] * len(self.ids)
        self.activity = [[0] * 5 for _ in self.ids]
        self.external_position = 0
        self.external_cash = 0.0
        self.books = {}
        self.orders, self.trades, self.checks = [], [], []
        self.last_trade_price = self.last_trade_t = None
        self.minute_volume = self.minute_trades = 0

    def submit(self, order, stage, *, passive=False):
        before = self.book.touch() if self.full_log else None
        result = self.book.submit(order, passive=passive)
        count = self.activity[order.agent_id]
        count[0] += 1
        count[1] += order.qty
        for fill in result.fills:
            self.apply_fill(fill, stage)
        if self.full_log:
            after = self.book.touch()
            self.orders.append({
                **vars(order), "order_id": result.order_id, "stage": stage,
                "mode": order.profile[0], "subtype": int(order.profile[1]),
                "filled_lots": result.filled_lots, "resting_lots": result.resting_lots,
                "cancelled_lots": result.cancelled_lots, "vwap_rub": result.vwap,
                **{"pre_" + key: value for key, value in before._asdict().items()},
                **{"post_" + key: value for key, value in after._asdict().items()},
            })
        return result

    def apply_fill(self, fill, stage):
        self.last_trade_price = fill.price
        self.last_trade_t = fill.t
        self.minute_volume += fill.lots
        self.minute_trades += 1
        self.activity[fill.taker][2] += fill.lots
        self.activity[fill.maker][3] += fill.lots
        notional = fill.lots * fill.price
        fee = notional * self.fee_bps / 10_000
        for agent_id, side in ((fill.buy, 1), (fill.sell, -1)):
            self.positions[agent_id] += side * fill.lots
            self.trade_cash[agent_id] -= side * notional
            self.fees[agent_id] += fee
        if self.full_log:
            self.trades.append({
                **vars(fill), "stage": stage, "notional_rub": notional, "fee_per_side_rub": fee,
                "buyer_position_after": self.positions[fill.buy],
                "seller_position_after": self.positions[fill.sell],
            })

    def quotes(self, quoter, t, reference, signal, stage, depth_step=None):
        agent_id = quoter.agent_id
        self.activity[agent_id][4] += self.book.withdraw(agent_id, t, stage)
        position = self.positions[agent_id]
        prices = quote_prices(quoter, position, reference, signal, self.book.touch())
        withdraw = 0
        if quoter.agent_type == "hft" and quoter.mode == "B":
            withdraw = hft_withdraw_side(signal)
        if depth_step is None:
            depth_step = t
        rank = self.quote_ranks[quoter.agent_type][quoter.slot]
        for side in (1, -1):
            if side == withdraw:
                continue
            remaining = quoter.risk_limit - side * position
            for price, base in zip(prices[side], quoter.base_lots):
                qty = min(remaining, depth_lots(base, self.depth, rank, depth_step))
                if qty > 0 and price > 0:
                    order = ba.Order(t, agent_id, side, qty, price, "GTT", None,
                                     quoter.agent_type, quoter.profile, stage)
                    self.submit(order, stage, passive=True)
                    remaining -= qty

    def dealer_batch(self, pending, t, opening, phase, signal_t):
        opening_levels = {
            side: [(price, row.order.agent_id, row.lots) for price, queue in levels.items()
                   for row in queue.values()]
            for side, levels in self.book.levels.items()
        }
        for agent_id, target, request in pending:
            before = self.positions[agent_id]
            profile = self.dealers[agent_id]
            order = make_dealer_order(t, agent_id, profile, request, opening.bid, opening.ask, reason=phase)
            available = 0
            execution = None
            pairs = []
            if order is not None:
                side = order["side"]
                limit = order["limit_price"]
                eligible = sum(lots for price, maker_id, lots in opening_levels[-side]
                               if maker_id != agent_id and side * (price - limit) <= 0)
                available = min(abs(request), eligible)
                execution = self.submit(ba.Order(**order), phase)
                pairs = [(fill.lots, fill.price) for fill in execution.fills]
            after, trades = record_execution(before, request, pairs, self.fee_bps)
            assert self.positions[agent_id] == after
            filled = abs(after - before)
            requested = abs(request)
            gap = abs(target - before)
            skipped = gap - requested
            price_shortage = requested - available
            queue_shortage = available - filled
            assert 0 <= filled <= available <= requested <= gap
            assert gap - filled == skipped + price_shortage + queue_shortage
            book = self.books[agent_id]
            book.fills.extend(trades)
            if phase == "liquidation":
                book.liquidation_lots += filled
            else:
                book.requested_hedge_lots += requested
                book.filled_hedge_lots += filled
                for name, value in (
                    ("requested_lots", requested), ("filled_lots", filled),
                    ("price_shortage_lots", price_shortage), ("queue_shortage_lots", queue_shortage),
                    ("skipped_lots", skipped), ("available_at_start_lots", available),
                ):
                    key = phase + "_" + name
                    book.fill_stats[key] = book.fill_stats.get(key, 0) + value
            if self.full_log:
                reason = "filled" if filled == requested else "partial_or_unfilled"
                if request == 0:
                    reason = "no_adjustment"
                elif order is None:
                    reason = "no_opposite_quote"
                self.checks.append({
                    "agent_id": agent_id, "profile": profile, "mode": profile[0], "subtype": int(profile[1]),
                    "event": phase, "signal_t": signal_t, "execution_t": t,
                    "position_before": before, "target": target, "position_after": after,
                    "gap_lots": gap, "requested_lots": request, "filled_lots": after - before,
                    "unfilled_lots": requested - filled, "skipped_lots": skipped,
                    "available_at_start_lots": available, "price_shortage_lots": price_shortage,
                    "queue_shortage_lots": queue_shortage,
                    "limit_price_rub": order["limit_price"] if order else None,
                    "order_id": execution.order_id if execution else None,
                    "vwap_rub": execution.vwap if execution else None,
                    "commission_rub": fsum(trade["fee"] for trade in trades), "reason": reason,
                })

    def settle_day(self, session, expiry_price, last_trade_age, expiry_source, mark, ticks):
        rows = []
        for agent_id, book in self.books.items():
            position = self.positions[agent_id]
            alternatives = terminal_result(book, position, expiry_price, mark, self.fee_bps, ticks)
            result, reserve_price, reserve_fee = alternatives[ticks]
            turnover = sum(abs(trade["signed_qty"]) * trade["price"] for trade in book.fills)
            actual_fees = fsum(trade["fee"] for trade in book.fills)
            notional = N_CALLS * book.strike
            profile = self.dealers[agent_id]
            rows.append({
                "session": session, "agent_id": agent_id, "profile": profile,
                "mode": profile[0], "subtype": int(profile[1]), "strike_rub": book.strike,
                "expiry_price_rub": expiry_price, "expiry_source": expiry_source,
                "expiry_trade_age_min": last_trade_age, "terminal_mark_rub": mark,
                "requested_hedge_lots": book.requested_hedge_lots,
                "filled_hedge_lots": book.filled_hedge_lots,
                "liquidation_filled_lots": book.liquidation_lots, "residual_signed_lots": position,
                "residual_lots": abs(position), "reserve_price_rub": reserve_price,
                "reserve_notional_rub": abs(position) * reserve_price if position else 0.0,
                "reserve_fee_rub": reserve_fee, "actual_fees_rub": actual_fees,
                "turnover_rub": turnover, "turnover_lots": sum(abs(trade["signed_qty"]) for trade in book.fills),
                "hedging_error_bps": 10_000 * result["hedging_error_rub"] / notional,
                **result, **book.fill_stats,
                **{"error_bps_reserve_" + str(k) + "t": 10_000 * alternatives[k][0]["hedging_error_rub"] / notional
                   for k in TERMINAL_TICKS},
            })
            if position:
                self.external_position += position
                self.external_cash -= position * reserve_price
                self.trade_cash[agent_id] += position * reserve_price
                self.positions[agent_id] = 0
                self.fees[agent_id] += reserve_fee
        return rows
def chartist_orders(agent, view, orders, side):
    result = []
    for order in orders:
        limit = agent._marketable_limit(view, side, agent.params["cap_ticks"])
        result.append(replace(order, side=side, limit_price=limit, reason="random_direction"))
    return result

def market_outputs(market, settings, final_mark, minute_rows, expiries, opening_state):
    fields = ["orders_submitted", "lots_submitted", "taker_lots", "maker_lots", "quote_cancellations"]
    activity_start, position_start, cash_start, fees_start, mark_start = opening_state
    activity = np.asarray(market.activity) - activity_start
    agents = pd.DataFrame(activity, columns=fields)
    agents["agent_id"] = range(len(market.ids))
    agents[["agent_type", "profile"]] = market.ids
    agents["mode"] = agents["profile"].str[0]
    agents["subtype"] = agents["profile"].str[1].astype(int)
    providers = [
        {"risk_limit": q.risk_limit, "distances": q.distances, "base_lots": q.base_lots}
        for q in market.mm + market.hft
    ]
    dealers = [
        {"n_calls": N_CALLS, "band": settings["band"], "limit_ticks": DEALER_PRICE_TOLERANCE[profile]}
        for profile in market.dealers.values()
    ]
    parameters = [json.dumps(agent.params, sort_keys=True) for agent in market.background]
    parameters.extend(json.dumps(row) for row in providers + dealers)
    agents["parameters"] = parameters
    agents["active"] = agents["orders_submitted"] > 0
    agents["position_start"] = position_start
    agents["position_end"] = market.positions
    agents["measured_cash_change_rub"] = np.asarray(market.trade_cash) - cash_start
    agents["measured_fees_rub"] = np.asarray(market.fees) - fees_start
    agents["measured_futures_pnl_rub"] = (agents["measured_cash_change_rub"] + agents["position_end"] * final_mark - agents["position_start"] * mark_start - agents["measured_fees_rub"])
    profiles = agents.groupby(["agent_type", "profile", "mode", "subtype"], sort=False).agg(
        agents=("agent_id", "size"), active_agents=("active", "sum"),
        **{name: (name, "sum") for name in fields},
    ).reset_index()
    measured_minutes = settings["measured_sessions"] * MINUTES
    profiles["orders_per_agent_per_100_min"] = profiles["orders_submitted"] / profiles["agents"] / (measured_minutes / 100)
    profiles["mean_submitted_lots"] = profiles["lots_submitted"] / profiles["orders_submitted"].replace(0, np.nan)
    profiles["taker_lots_per_agent"] = profiles["taker_lots"] / profiles["agents"]
    profiles["maker_lots_per_agent"] = profiles["maker_lots"] / profiles["agents"]

    expiry = pd.DataFrame(expiries)
    requested = int(expiry["requested_hedge_lots"].sum())
    filled = int(expiry["filled_hedge_lots"].sum())
    ages = expiry["expiry_trade_age_min"].dropna()
    summary = {
        **settings, "total_steps": (settings["warmup_sessions"] + settings["measured_sessions"]) * MINUTES,
        "measured_steps": measured_minutes, "n_agents": len(market.ids),
        "n_dealer_expiries": len(expiry), "rmse_bps": sqrt(expiry["hedging_error_bps"].pow(2).mean()),
        "mean_error_bps": expiry["hedging_error_bps"].mean(),
        "requested_hedge_lots": requested, "filled_hedge_lots": filled,
        "fill_ratio": filled / requested if requested else None,
        "turnover_rub": expiry["turnover_rub"].sum(), "turnover_lots": int(expiry["turnover_lots"].sum()),
        "actual_fees_rub": expiry["actual_fees_rub"].sum(), "reserve_fee_rub": expiry["reserve_fee_rub"].sum(),
        "fees_rub": expiry["fees_rub"].sum(), "residual_lots": int(expiry["residual_lots"].sum()),
        "residual_dealer_expiries": int(expiry["residual_lots"].gt(0).sum()),
        "reserve_notional_rub": expiry["reserve_notional_rub"].sum(),
        "max_expiry_trade_age_min": int(ages.max()) if len(ages) else None,
    }
    for ticks in TERMINAL_TICKS:
        col = "error_bps_reserve_" + str(ticks) + "t"
        summary["rmse_bps_reserve_" + str(ticks) + "t"] = sqrt(expiry[col].pow(2).mean())
    for phase in ("issue", "rebalance"):
        for name in (
            "requested_lots", "filled_lots", "price_shortage_lots",
            "queue_shortage_lots", "skipped_lots", "available_at_start_lots",
        ):
            key = phase + "_" + name
            summary[key] = int(expiry[key].sum())
        phase_requested = summary[phase + "_requested_lots"]
        for name in ("filled", "price_shortage", "queue_shortage"):
            count = summary[phase + "_" + name + "_lots"]
            summary[phase + "_" + name + "_share"] = count / phase_requested if phase_requested else None
    for name in ("price_shortage", "queue_shortage"):
        col = name + "_lots"
        count = summary["issue_" + col] + summary["rebalance_" + col]
        summary[col] = count
        summary[name + "_share"] = count / requested if requested else None
    assert filled + summary["price_shortage_lots"] + summary["queue_shortage_lots"] == requested
    return MarketResult(
        summary, pd.DataFrame(minute_rows), expiry, profiles, agents, pd.DataFrame(market.orders),
        pd.DataFrame(market.trades), pd.DataFrame(market.book.cancellations), pd.DataFrame(market.checks),
    )

def run_market(seed, strategy, fee_bps, depth, *, warmup_sessions=5, measured_sessions=20, full_log=False, terminal_ticks=3, band=5, trend_enabled=True, quote_weight=0.35, forecast=None, fundamental_sensitivity=False):
    if strategy not in ("full", "threshold") or depth not in DEPTHS:
        raise ValueError("Choose full or threshold and one of the five depth values.")
    if not isfinite(fee_bps) or fee_bps < 0:
        raise ValueError("Commission must be finite and nonnegative.")
    if warmup_sessions < 0 or measured_sessions < 1 or terminal_ticks not in TERMINAL_TICKS or band < 0:
        raise ValueError("Invalid run length, hedge band or closing convention.")
    if not 0 <= quote_weight <= 1 or (forecast is not None and not callable(forecast)):
        raise ValueError("Check the quoting weight and the volatility forecast.")

    market = Market(seed, fee_bps, depth, full_log, fundamental_sensitivity)
    n_steps = (warmup_sessions + measured_sessions) * MINUTES
    news = ba.FundamentalProcess(seed, V0=START_PRICE, sigma_v=NEWS_VOL_1M, n_steps=n_steps)
    ordering = np.random.default_rng(np.random.SeedSequence([seed, 0, 29]))
    trend_rng = np.random.default_rng(np.random.SeedSequence([seed, 47]))
    trend_signs = 2 * trend_rng.integers(0, 2, size=(n_steps, 20)) - 1
    return_window = deque(maxlen=60)
    vol_1m = OPENING_VOL_ANNUAL / sqrt(YEAR_MINUTES)
    mark = float(START_PRICE)
    minute_rows, expiries = [], []
    pending = []
    expiry_price = expiry_age = expiry_source = None
    opening_state = None

    for t in range(n_steps):
        session, minute = divmod(t, MINUTES)
        measured = session >= warmup_sessions
        if t == warmup_sessions * MINUTES:
            opening_state = (
                np.asarray(market.activity), np.asarray(market.positions),
                np.asarray(market.trade_cash), np.asarray(market.fees), mark,
            )
        if minute == 0:
            marks, session_returns = [], []
            market.last_trade_price = market.last_trade_t = None
        market.minute_volume = market.minute_trades = 0
        market.book.expire(t)
        fair = news.value(t)
        reference = floor((1 - quote_weight) * mark + quote_weight * fair + 0.5)

        providers = ordering.permutation(40)
        dealer_order = 100 + ordering.permutation(20)
        background_order = ordering.permutation(60)
        fast_order = ordering.permutation(20)
        prior_checks = session * len(CHECKS) + min(len(CHECKS), (minute + 3) // 5)
        depth_step = prior_checks if pending else t - prior_checks
        for agent_id in range(60, 100):
            count = market.book.withdraw(agent_id, t, "opening_refresh")
            market.activity[agent_id][4] += count
        for slot in providers:
            if slot < 20:
                market.quotes(market.mm[slot], t, reference, None, "mm_open", depth_step)
        maker_touch = market.book.touch()
        for slot in providers:
            if slot >= 20:
                market.quotes(market.hft[slot - 20], t, reference, maker_touch, "hft_open", depth_step)
        opening = market.book.touch()

        if pending:
            batch = [pending[agent_id - 100] for agent_id in dealer_order]
            phase = "issue" if minute == 1 else "rebalance"
            market.dealer_batch(batch, t, opening, phase, t - 1)
            pending = []
        if minute > PAYOFF_MINUTE:
            close_orders = [(agent_id, 0, -market.positions[agent_id]) for agent_id in dealer_order]
            market.dealer_batch(close_orders, t, opening, "liquidation", session * MINUTES + PAYOFF_MINUTE)

        view = ba.MarketView(t, minute, opening.bid, opening.ask, mark, np.asarray(marks))
        orders = []
        for agent in market.background:
            agent_orders = agent.act(view, fair, max(vol_1m, 1e-9))
            if not trend_enabled and agent.agent_type == "chartist":
                side = int(trend_signs[t, agent.agent_id - 20])
                agent_orders = chartist_orders(agent, view, agent_orders, side)
            orders.append(agent_orders)
        for slot in background_order[:30]:
            for order in orders[slot]:
                market.submit(order, "background_early")
        midstep = market.book.touch()
        best_changed = (midstep.bid, midstep.ask) != (opening.bid, opening.ask)
        imbalance_changed = hft_withdraw_side(midstep) != hft_withdraw_side(maker_touch)
        for slot in fast_order:
            quoter = market.hft[slot]
            if (quoter.mode == "A" and best_changed) or (quoter.mode == "B" and imbalance_changed):
                market.quotes(quoter, t, reference, midstep, "hft_update", t)
        for slot in background_order[30:]:
            for order in orders[slot]:
                market.submit(order, "background_late")

        end = market.book.touch()
        minute_trade = market.last_trade_price if market.last_trade_t == t else None
        if minute_trade is not None:
            current_mark, mark_source = float(minute_trade), "trade"
        elif end.mid is not None:
            current_mark, mark_source = end.mid, "mid"
        else:
            current_mark, mark_source = mark, "carry"
        ret = log(current_mark / mark) if minute else None
        if ret is not None:
            return_window.append(ret)
            session_returns.append(ret)
        mark = current_mark
        marks.append(mark)
        vol_missing = len(return_window) < 60
        vol_1m = OPENING_VOL_ANNUAL / sqrt(YEAR_MINUTES) if vol_missing else stdev(return_window)
        vol_annual = vol_1m * sqrt(YEAR_MINUTES)
        min_to_payoff = max(PAYOFF_MINUTE - minute, 0)
        years_to_payoff = min_to_payoff / YEAR_MINUTES
        hedge_vol_annual = None

        if minute in CHECKS:
            hedge_vol_annual = vol_annual
            if minute == 0:
                premium, _ = black76_call(mark, mark, vol_annual, years_to_payoff)
                market.books = {agent_id: DealerBook(mark, premium, []) for agent_id in market.dealers}
            elif forecast is not None:
                hedge_vol_annual = forecast(tuple(session_returns), min_to_payoff)
                if not isfinite(hedge_vol_annual) or hedge_vol_annual < 0:
                    raise ValueError("The forecast must return nonnegative annual volatility.")
            for agent_id, book in market.books.items():
                target, request = hedge_request(
                    mark, book.strike, hedge_vol_annual, years_to_payoff, market.positions[agent_id],
                    strategy, band=band, at_issue=(minute == 0),
                )
                pending.append((agent_id, target, request))
        if minute == PAYOFF_MINUTE:
            expiry_price, expiry_age, expiry_source = payoff_reference(
                market.last_trade_price, market.last_trade_t, t, mark,
            )
        if minute == MINUTES - 1:
            day_rows = market.settle_day(session, expiry_price, expiry_age, expiry_source, mark, terminal_ticks)
            if measured:
                expiries.extend(day_rows)
            assert all(market.positions[agent_id] == 0 for agent_id in market.dealers)
            assert sum(market.positions) + market.external_position == 0
            assert abs(fsum(market.trade_cash) + market.external_cash) < 1e-6
            market.book.clear(t)

        if measured or full_log:
            spread = end.ask - end.bid if end.ask is not None and end.bid is not None else None
            age = t - market.last_trade_t if market.last_trade_t is not None else None
            minute_rows.append({
                "t": t, "session": session, "minute_of_window": minute,
                "hhmm": str(10 + minute // 60) + ":" + str(minute % 60).zfill(2), "measured": measured,
                "fair_value": fair, "last_trade_price": market.last_trade_price, "last_trade_age_min": age,
                "minute_trade_price": minute_trade, "mark": mark, "mid": end.mid, "mark_source": mark_source,
                "volume": market.minute_volume, "trade_count": market.minute_trades,
                "ret": ret, "vol_1m": vol_1m, "vol_annual": vol_annual, "vol_missing": vol_missing,
                "hedge_vol_annual": hedge_vol_annual, "min_to_payoff": min_to_payoff,
                "years_to_payoff": years_to_payoff, "spread": spread,
                "best_bid": end.bid, "best_ask": end.ask, "bid_lots": end.bid_lots, "ask_lots": end.ask_lots,
                "open_bid": opening.bid, "open_ask": opening.ask,
                "open_bid_lots": opening.bid_lots, "open_ask_lots": opening.ask_lots,
                "post_flow_imbalance": midstep.imbalance, "first_dealer_id": int(dealer_order[0]),
                "dealer_position_lots": sum(market.positions[100:120]),
                "net_market_position_lots": sum(market.positions),
                "external_position_lots": market.external_position,
            })

    settings = {
        "seed": int(seed), "strategy": strategy, "fee_bps": fee_bps, "depth": depth, "band": band,
        "warmup_sessions": warmup_sessions, "measured_sessions": measured_sessions,
        "quote_weight": quote_weight, "trend_enabled": trend_enabled, "terminal_ticks": terminal_ticks,
        "forecast_enabled": forecast is not None, "fundamental_sensitivity": fundamental_sensitivity,
    }
    return market_outputs(market, settings, mark, minute_rows, expiries, opening_state)
