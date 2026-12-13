"""Three background roles for the Si simulation, with four profiles per role.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

STREAM_AGENT = 11
STREAM_NEWS = 7
TICK = 1
PROFILE_ORDER = ("A1", "A2", "B1", "B2")
SENSITIVITY_OFFSETS = (0, 12)

DEFAULT_PARAMS = {
    "fundamentalist": (
        dict(a_lots_per_sigma=1.0, q_max=5, participation=0.25),
        {
            "A1": dict(k_theta=0.5, value_shift_ticks=-5),
            "A2": dict(k_theta=0.5, value_shift_ticks=5),
            "B1": dict(k_theta=2.0, value_shift_ticks=-5),
            "B2": dict(k_theta=2.0, value_shift_ticks=5),
        },
    ),
    "chartist": (
        dict(b_lots=2, participation=0.25, cap_ticks=2),
        {
            "A1": dict(tau=5, min_move_ticks=1),
            "A2": dict(tau=5, min_move_ticks=2),
            "B1": dict(tau=30, min_move_ticks=1),
            "B2": dict(tau=30, min_move_ticks=2),
        },
    ),
    "noise": (
        dict(cap_ticks=2, p_dist=0.30, ttl=10),
        {
            "A1": dict(arrival_prob=0.30, q_min=1, q_max=2, marketable_share=0.25),
            "A2": dict(arrival_prob=0.30, q_min=1, q_max=2, marketable_share=0.75),
            "B1": dict(arrival_prob=0.03, q_min=5, q_max=15, marketable_share=0.25),
            "B2": dict(arrival_prob=0.03, q_min=5, q_max=15, marketable_share=0.75),
        },
    ),
}

PROFILE_COUNTS = {
    "fundamentalist": dict(A1=9, A2=3, B1=6, B2=2),
    "chartist": dict(A1=7, A2=5, B1=5, B2=3),
    "noise": dict(A1=7, A2=5, B1=5, B2=3),
}


@dataclass
class Order:
    t: int
    agent_id: int
    side: int
    qty: int
    limit_price: int
    tif: str
    expire_t: Optional[int]
    agent_type: str
    profile: str
    reason: str


@dataclass
class MarketView:
    t: int
    session_step: int
    best_bid: Optional[int]
    best_ask: Optional[int]
    mark: float
    mark_history: np.ndarray


class FundamentalProcess:
    def __init__(self, seed, V0, sigma_v, n_steps, intraday_profile=None, steps_per_session=240):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, STREAM_NEWS]))
        shocks = rng.standard_normal(n_steps)
        scale = np.ones(n_steps)
        if intraday_profile is not None:
            profile = np.asarray(intraday_profile, dtype=float)
            scale = profile[np.arange(n_steps) % steps_per_session]
        self.logV = math.log(V0) + np.cumsum(sigma_v * scale * shocks)
        self.V = np.exp(self.logV)

    def value(self, t):
        return float(self.V[t])


class BackgroundAgent:
    agent_type = "base"

    def __init__(self, agent_id, profile, seed, params):
        self.agent_id = agent_id
        self.profile = profile
        self.mode = profile[0]
        self.subtype = int(profile[1])
        self.params = dict(params)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, agent_id, STREAM_AGENT]))
        self.n_orders = 0
        self.lots_submitted = 0

    def _draw(self):
        return self.rng.random(4), self.rng.standard_normal(1)

    def describe(self):
        return dict(agent_id=self.agent_id, agent_type=self.agent_type,
                    profile=self.profile, mode=self.mode, subtype=self.subtype, **self.params)

    def _order(self, view, side, qty, limit, tif, ttl, reason):
        self.n_orders += 1
        self.lots_submitted += qty
        expire = view.t + ttl if tif == "GTT" else None
        return Order(view.t, self.agent_id, int(side), int(qty), int(limit), tif,
                     expire, self.agent_type, self.profile, reason)

    @staticmethod
    def _marketable_limit(view, side, cap_ticks):
        if side > 0:
            quote = view.best_ask if view.best_ask is not None else math.ceil(view.mark)
            return quote + cap_ticks * TICK
        quote = view.best_bid if view.best_bid is not None else math.floor(view.mark)
        return quote - cap_ticks * TICK


class Fundamentalist(BackgroundAgent):
    agent_type = "fundamentalist"

    def act(self, view, V_t, vol_1m):
        draws, _ = self._draw()
        params = self.params
        common_scale = vol_1m * V_t
        threshold = params["k_theta"] * common_scale
        private_value = V_t + params["value_shift_ticks"] * TICK
        gap = private_value - view.mark
        if common_scale <= 0 or abs(gap) <= threshold or draws[0] >= params["participation"]:
            return []

        side = 1 if gap > 0 else -1
        lots = round(params["a_lots_per_sigma"] * (abs(gap) - threshold) / common_scale)
        qty = min(params["q_max"], max(1, lots))
        if side > 0:
            limit = math.floor(private_value - threshold / 2)
        else:
            limit = math.ceil(private_value + threshold / 2)
        return [self._order(view, side, qty, limit, "IOC", 0, "fundamental gap")]


class Chartist(BackgroundAgent):
    agent_type = "chartist"

    def act(self, view, V_t, vol_1m):
        draws, _ = self._draw()
        params = self.params
        lookback = params["tau"]
        history = view.mark_history
        if len(history) <= lookback or draws[0] >= params["participation"]:
            return []

        move = history[-1] - history[-1 - lookback]
        if abs(move) < params["min_move_ticks"] * TICK:
            return []
        side = 1 if move > 0 else -1
        limit = self._marketable_limit(view, side, params["cap_ticks"])
        return [self._order(view, side, params["b_lots"], limit, "IOC", 0, "trend")]


class NoiseTrader(BackgroundAgent):
    agent_type = "noise"

    def act(self, view, V_t, vol_1m):
        draws, _ = self._draw()
        params = self.params
        if draws[0] >= params["arrival_prob"]:
            return []

        side = 1 if draws[1] < 0.5 else -1
        size_range = params["q_max"] - params["q_min"] + 1
        qty = params["q_min"] + math.floor(draws[2] * size_range)
        marketable_share = params["marketable_share"]
        if draws[3] < marketable_share:
            limit = self._marketable_limit(view, side, params["cap_ticks"])
            return [self._order(view, side, qty, limit, "IOC", 0, "noise-taker")]

        rest_draw = (draws[3] - marketable_share) / (1 - marketable_share)
        offset_ticks = math.floor(math.log(max(1e-12, 1 - rest_draw)) / math.log(1 - params["p_dist"]))
        if side > 0:
            quote = view.best_bid if view.best_bid is not None else math.floor(view.mark) - TICK
            limit = quote - offset_ticks * TICK
        else:
            quote = view.best_ask if view.best_ask is not None else math.ceil(view.mark) + TICK
            limit = quote + offset_ticks * TICK
        return [self._order(view, side, qty, limit, "GTT", params["ttl"], "noise-maker")]


CLASSES = {"fundamentalist": Fundamentalist, "chartist": Chartist, "noise": NoiseTrader}


def make_background_agents(seed, id_start=0, params=DEFAULT_PARAMS, *, fundamental_sensitivity=False):
    agents = []
    for role, agent_class in CLASSES.items():
        shared, profiles = params[role]
        for profile in PROFILE_ORDER:
            for _ in range(PROFILE_COUNTS[role][profile]):
                offset = len(agents)
                label = profile
                if fundamental_sensitivity and offset in SENSITIVITY_OFFSETS:
                    label = profile[0] + "2"
                agent_params = {**shared, **profiles[profile]}
                if label != profile:
                    agent_params["value_shift_ticks"] *= -1
                agents.append(agent_class(id_start + offset, label, seed, agent_params))
    return agents
