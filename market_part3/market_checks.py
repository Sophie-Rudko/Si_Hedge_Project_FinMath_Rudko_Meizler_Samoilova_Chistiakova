from itertools import combinations
from math import isclose

import numpy as np
import pandas as pd

import background_agents as ba
import market_engine as me
from dealer_rules import make_dealer_order, record_execution

def limit_order(t, owner, side, lots, price, tif="IOC", expiry=None):
    return ba.Order(t, owner, side, lots, price, tif, expiry, "test", "A1", "test")

def check_matching():
    rows = []
    for side in (1, -1):
        book = me.OrderBook(trace=True)
        prices = [100 + 2 * side, 100, 100, 100 + 4 * side]
        for owner, (price, lots) in enumerate(zip(prices, [5, 2, 4, 7])):
            book.submit(limit_order(0, owner, -side, lots, price, "GTT", 4))
        result = book.submit(limit_order(1, 4, side, 12, prices[0]))
        assert [fill.maker for fill in result.fills] == [1, 2, 0]
        assert [fill.lots for fill in result.fills] == [2, 4, 5]
        assert [fill.price for fill in result.fills] == [100, 100, prices[0]]
        assert isclose(result.vwap, (600 + 5 * prices[0]) / 11)
        assert (result.filled_lots, result.resting_lots, result.cancelled_lots) == (11, 0, 1)
        none = book.submit(limit_order(2, 4, side, 1, prices[0]))
        assert none.filled_lots == 0 and none.vwap is None
        book.expire(4)
        assert book.touch() == me.Touch(None, 0, None, 0)
        rows.append((side, 12, 11, 1, result.vwap))

    book = me.OrderBook()
    book.submit(limit_order(0, 0, -1, 2, 100, "GTT", 3))
    book.submit(limit_order(0, 1, -1, 1, 100, "GTT", 3))
    result = book.submit(limit_order(1, 0, 1, 3, 100, "GTT", 3))
    assert [fill.sell for fill in result.fills] == [1]
    assert result.cancelled_lots == 2 and result.resting_lots == 0
    assert book.touch() == me.Touch(None, 0, 100, 2)
    return pd.DataFrame(rows, columns=["side", "requested_lots", "filled_lots", "cancelled_lots", "vwap"])

def check_depth():
    rows = []
    for depth in me.DEPTHS:
        for base in (1, 2, 3):
            sizes = np.array([[me.depth_lots(base, depth, rank, step) for rank in range(20)]
                              for step in range(48)])
            total = int(20 * base * depth)
            assert (sizes.sum(axis=1) == total).all()
            assert np.all(sizes[:4].sum(axis=0) == total / 5)
            assert np.ptp(sizes[:47].sum(axis=0)) <= 1
            first = [me.depth_lots(base, depth, rank, 47 * day) for day in range(20) for rank in range(20)]
            assert (np.array(first).reshape(20, 20).sum(axis=0) == total).all()
            rows.append((depth, base, total))
    return pd.DataFrame(rows, columns=["depth", "base_lots", "pre_cap_lots"])

def order_terms(orders):
    return tuple((order.side, order.qty, order.limit_price, order.tif) for order in orders)

def check_profiles():
    market = me.Market(seed=7, fee_bps=1, depth=1.0, full_log=True)
    profiles = ("A1", "A2", "B1", "B2")
    census = pd.DataFrame(market.ids, columns=["role", "profile"]).value_counts()
    assert len(census) == 24 and census.sum() == 120
    for role in census.index.get_level_values("role").unique():
        counts = [census.loc[role, profile] for profile in profiles]
        assert counts == ([9, 3, 6, 2] if role == "fundamentalist" else [7, 5, 5, 3])

    records = {}
    for role in ba.CLASSES:
        agents = {a.profile: a for a in market.background if a.agent_type == role}
        records[role] = {p: [] for p in profiles}
        for agent in agents.values():
            agent._draw = lambda: (np.array([.01, .1, .6, .5]), np.array([0.]))
        probes = [(gap, 0, 0) for gap in (-100, -80, -25, -20, 0, 20, 25, 80, 100)]
        probes += [(0, short, long) for short in (-2, -1, 1, 2) for long in (-2, -1, 1, 2)]
        for gap, short, long in probes:
            mark = 80000 + gap
            history = np.full(31, mark)
            history[0], history[-6] = mark - long, mark - short
            view = ba.MarketView(30, 30, mark - 1, mark + 1, mark, history)
            for profile, agent in agents.items():
                records[role][profile].append(order_terms(agent.act(view, 80000, .0005)))

    touch = me.Touch(98, 9, 102, 1)
    for agents in (market.mm, market.hft):
        role = agents[0].agent_type
        seen = {}
        for agent in agents:
            if agent.profile in seen:
                continue
            probe = me.Market(seed=7, fee_bps=1, depth=1.0, full_log=True)
            probe.positions[agent.agent_id] = 30
            probe.quotes(agent, 0, 100, touch, "profile_check")
            seen[agent.profile] = [tuple((row["side"], row["qty"], row["limit_price"]) for row in probe.orders)]
        records[role] = seen

    records["option_dealer"] = {}
    for profile in profiles:
        buy = make_dealer_order(0, 100, profile, 7, 98, 102)
        sell = make_dealer_order(0, 100, profile, -7, 98, 102)
        assert buy["qty"] == sell["qty"] == 7 and buy["limit_price"] - 102 == 98 - sell["limit_price"]
        records["option_dealer"][profile] = [(buy["limit_price"], sell["limit_price"])]

    rows = []
    for role, results in records.items():
        for left, right in combinations(profiles, 2):
            differences = [i for i, (a, b) in enumerate(zip(results[left], results[right])) if a != b]
            assert differences, (role, left, right)
            i = differences[0]
            rows.append((role, left, right, i, str(results[left][i]), str(results[right][i])))
    assert len(rows) == 36
    return pd.DataFrame(rows, columns=["role", "first", "second", "probe", "first_order", "second_order"])

def check_queue():
    rows = []
    for side in (1, -1):
        market = me.Market(seed=7, fee_bps=1, depth=1.0, full_log=True)
        for aid in (100, 101):
            market.books[aid] = me.DealerBook(strike=100, premium=1, fills=[])
        market.submit(limit_order(0, 0, -side, 4, 100, "GTT"), "test")
        market.submit(limit_order(0, 1, -side, 3, 100 + 2 * side, "GTT"), "test")
        batch = [(100, 7 * side, 2 * side), (101, 11 * side, 6 * side)]
        market.dealer_batch(batch, 1, market.book.touch(), "rebalance", 0)
        one, two = market.checks
        assert one["available_at_start_lots"] == 2 and one["filled_lots"] == 2 * side
        assert two["requested_lots"] == 6 * side and two["filled_lots"] == 2 * side
        assert two["gap_lots"] == 11 and two["available_at_start_lots"] == 4
        assert (two["price_shortage_lots"], two["queue_shortage_lots"]) == (2, 2)
        assert two["position_after"] == 2 * side and isclose(two["commission_rub"], .02)
        rows.append((side, 11, 6, 4, 2, 5, 2, 2))
        market.book.clear(2)
        market.dealer_batch([(101, 13 * side, 6 * side)], 2, market.book.touch(), "rebalance", 1)
        empty = market.checks[-1]
        assert empty["available_at_start_lots"] == empty["filled_lots"] == empty["queue_shortage_lots"] == 0
        assert empty["price_shortage_lots"] == 6
    return pd.DataFrame(rows, columns=["side", "gap", "request", "available", "filled", "policy_gap", "price_shortage", "queue_shortage"])

def check_terminal():
    for t, trade_t, source, price, age in [(235, None, "mark_no_trade", 102, None),
                                            (475, 239, "mark_no_trade", 102, None),
                                            (475, 240, "last_trade", 101, 235),
                                            (475, 475, "last_trade", 101, 0)]:
        ref, actual_age, kind = me.payoff_reference(101 if trade_t is not None else None, trade_t, t, 102)
        assert (ref, kind) == (price, source)
        assert pd.isna(actual_age) if age is None else actual_age == age

    rows = []
    for qty in (-3, 0, 3):
        fills = [(abs(qty), 100)] if qty else []
        position, trades = record_execution(0, qty, fills, 1)
        book = me.DealerBook(strike=100, premium=.2, fills=trades)
        alternatives = me.terminal_result(book, position, 101, 102, 1, 3)
        for ticks in (1, 3, 5):
            result, reserve_price, fee = alternatives[ticks]
            price = 102 - int(np.sign(qty)) * ticks
            gross = qty * (price - 100)
            expected = 20 + gross - 100 - abs(qty) * (100 + price) / 10000
            assert isclose(result["hedging_error_rub"], expected)
            assert isclose(fee, abs(qty) * price / 10000)
            assert reserve_price == (price if qty else None)
            rows.append((qty, ticks, reserve_price, fee, expected))
    return pd.DataFrame(rows, columns=["residual_lots_signed", "ticks", "reserve_price", "reserve_fee_rub",
                                       "error_rub"])

def check_trace(result):
    minutes = result.minutes
    trades = result.trades
    orders = result.orders
    checks = result.dealer_checks
    expiries = result.dealer_expiries
    assert result.summary["n_agents"] == 120
    assert len(result.profiles) == 24 and result.profiles.agents.sum() == 120
    assert result.profiles.active_agents.gt(0).all()
    reported = result.profiles.set_index(["agent_type", "profile"]).active_agents.sort_index()
    active = result.agents.groupby(["agent_type", "profile"]).active.sum().sort_index()
    np.testing.assert_array_equal(reported, active)
    assert (orders.qty == orders.filled_lots + orders.resting_lots + orders.cancelled_lots).all()
    assert orders.loc[orders.filled_lots == 0, "vwap_rub"].isna().all()
    assert trades.buy.ne(trades.sell).all() and trades.lots.gt(0).all()
    assert np.allclose(trades.fee_per_side_rub, trades.notional_rub * result.summary["fee_bps"] / 10000)
    assert np.allclose(trades.notional_rub, trades.lots * trades.price)
    assert (minutes.net_market_position_lots + minutes.external_position_lots == 0).all()
    assert minutes.volume.sum() == trades.lots.sum()
    for side, field in [("buy", "buyer_position_after"), ("sell", "seller_position_after")]:
        for start, limit in [(60, 80), (80, 40)]:
            positions = trades.loc[trades[side].between(start, start + 19), field]
            assert positions.abs().le(limit).all()
    assert minutes.dropna(subset=["best_bid", "best_ask"]).eval("best_bid < best_ask").all()
    both = minutes.dropna(subset=["minute_trade_price"])
    assert np.allclose(both.mark, both.minute_trade_price)
    trades_by_time = trades.groupby("t")
    np.testing.assert_array_equal(both.t, trades_by_time.price.last().index)
    np.testing.assert_allclose(both.minute_trade_price, trades_by_time.price.last())
    np.testing.assert_array_equal(minutes.volume, trades_by_time.lots.sum().reindex(minutes.t, fill_value=0))

    measured = minutes.loc[minutes.measured]
    measured_trades = trades.loc[trades["t"] >= measured["t"].iloc[0]]
    measured_fees = np.zeros(len(result.agents))
    for side in ("buy", "sell"):
        np.add.at(measured_fees, measured_trades[side], measured_trades["fee_per_side_rub"])
    np.add.at(measured_fees, expiries["agent_id"], expiries["reserve_fee_rub"])
    np.testing.assert_allclose(measured_fees, result.agents["measured_fees_rub"], atol=1e-8)

    hedge = checks.loc[checks.event.isin(["issue", "rebalance"])]
    assert hedge.execution_t.sub(hedge.signal_t).eq(1).all()
    assert set(hedge.signal_t % me.MINUTES) == set(me.CHECKS)
    assert hedge.groupby(["agent_id", hedge.signal_t // me.MINUTES]).size().eq(len(me.CHECKS)).all()
    gap, request = hedge.gap_lots, hedge.requested_lots.abs()
    available, filled = hedge.available_at_start_lots, hedge.filled_lots.abs()
    assert (gap.ge(request) & request.ge(available) & available.ge(filled)).all()
    assert (request - available).eq(hedge.price_shortage_lots).all()
    assert (available - filled).eq(hedge.queue_shortage_lots).all()
    assert (hedge.position_after - hedge.position_before).eq(hedge.filled_lots).all()
    assert (hedge.target - hedge.position_before).abs().eq(gap).all()
    assert np.sign(hedge.filled_lots[filled > 0]).eq(np.sign(hedge.requested_lots[filled > 0])).all()
    liquidation = checks.loc[checks.event.eq("liquidation")]
    assert (liquidation.execution_t % me.MINUTES).between(me.PAYOFF_MINUTE + 1, me.MINUTES - 1).all()
    assert (liquidation.requested_lots == -liquidation.position_before).all()

    summary = result.summary
    scored = hedge.loc[hedge.execution_t.isin(measured.t)]
    assert scored.requested_lots.abs().sum() == summary["requested_hedge_lots"]
    assert scored.filled_lots.abs().sum() == summary["filled_hedge_lots"]
    assert isclose(summary["rmse_bps"], np.sqrt(np.mean(expiries.hedging_error_bps ** 2)))
    assert result.agents.loc[result.agents.agent_type == "option_dealer", "position_end"].eq(0).all()

    for session, books in expiries.groupby("session"):
        start = session * me.MINUTES
        tick = start + me.PAYOFF_MINUTE
        trades_today = trades.loc[trades.t.between(start, start + me.MINUTES - 1)]
        past = trades_today.loc[trades_today.t <= tick]
        if len(past):
            expected_payoff_mark = past.price.iloc[-1]
            assert books.expiry_source.eq("last_trade").all()
            assert books.expiry_trade_age_min.eq(tick - past.t.iloc[-1]).all()
        else:
            expected_payoff_mark = minutes.loc[minutes.t.eq(tick), "mark"].item()
            assert books.expiry_source.eq("mark_no_trade").all() and books.expiry_trade_age_min.isna().all()
        assert books.expiry_price_rub.eq(expected_payoff_mark).all()
        mark = minutes.loc[minutes.t.eq(start + me.MINUTES - 1), "mark"].item()
        for entry in books.itertuples(index=False):
            buys = trades_today.loc[trades_today.buy.eq(entry.agent_id)]
            sells = trades_today.loc[trades_today.sell.eq(entry.agent_id)]
            remaining = int(buys.lots.sum() - sells.lots.sum())
            assert remaining == entry.residual_signed_lots
            turnover = buys.notional_rub.sum() + sells.notional_rub.sum()
            assert isclose(turnover, entry.turnover_rub)
            assert int(buys.lots.sum() + sells.lots.sum()) == entry.turnover_lots
            actual_fee = turnover * summary["fee_bps"] / 10000
            assert isclose(actual_fee, entry.actual_fees_rub)
            payoff = 100 * max(expected_payoff_mark - entry.strike_rub, 0)
            assert entry.option_payoff_rub == payoff
            for ticks in (1, 3, 5):
                reserve_price = max(1, mark - int(np.sign(remaining)) * ticks)
                reserve_fee = abs(remaining) * reserve_price * summary["fee_bps"] / 10000
                gross = sells.notional_rub.sum() - buys.notional_rub.sum() + remaining * reserve_price
                error = entry.premium_received_rub + gross - payoff - actual_fee - reserve_fee
                error_bps = 10000 * error / (100 * entry.strike_rub)
                assert isclose(getattr(entry, "error_bps_reserve_" + str(ticks) + "t"), error_bps, abs_tol=1e-8)
                if ticks == summary["terminal_ticks"]:
                    assert isclose(entry.reserve_fee_rub, reserve_fee)
                    assert isclose(entry.hedging_error_rub, error, abs_tol=1e-6)

def run_acceptance():
    tables = {"matching": check_matching(), "profiles": check_profiles(), "depth": check_depth(),
              "queue": check_queue(), "terminal": check_terminal()}
    pairs = []
    previous_news = None
    for seed in (7, 17, 57):
        detailed = seed == 7
        full = me.run_market(seed, "full", 1, 1., warmup_sessions=1, measured_sessions=1, full_log=detailed)
        threshold = me.run_market(seed, "threshold", 1, 1., warmup_sessions=1, measured_sessions=1,
                                  full_log=detailed)
        if detailed:
            teaching_result = full
            check_trace(full)
            check_trace(threshold)
            repeat = me.run_market(seed, "full", 1, 1., warmup_sessions=1, measured_sessions=1)
            pd.testing.assert_series_equal(pd.Series(full.summary), pd.Series(repeat.summary))
            pd.testing.assert_frame_equal(full.minutes.loc[full.minutes.measured].reset_index(drop=True),
                                          repeat.minutes, check_dtype=False)
            pd.testing.assert_frame_equal(full.dealer_expiries, repeat.dealer_expiries)
        news = full.minutes.loc[full.minutes.measured, "fair_value"].to_numpy()
        other_news = threshold.minutes.loc[threshold.minutes.measured, "fair_value"].to_numpy()
        np.testing.assert_array_equal(news, other_news)
        full_order = full.minutes.loc[full.minutes.measured, "first_dealer_id"]
        threshold_order = threshold.minutes.loc[threshold.minutes.measured, "first_dealer_id"]
        np.testing.assert_array_equal(full_order, threshold_order)
        if previous_news is not None:
            assert not np.array_equal(news, previous_news)
        previous_news = news
        pairs.append((seed, full.summary["fill_ratio"], threshold.summary["fill_ratio"]))
    tables["paired_controls"] = pd.DataFrame(pairs, columns=["seed", "full_fill_ratio", "threshold_fill_ratio"])
    return teaching_result, tables
