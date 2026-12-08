"""
logistics_sim.py
================
Discrete-time Monte Carlo simulation of a regional distribution network.

System modelled
---------------
One Distribution Centre (DC) replenishes N retail stores every day using a
fleet of capacitated trucks.  The DC itself is replenished from an external
supplier with a stochastic lead time.

Three logistics decision areas interact in one model:

1. INVENTORY   - (s, S) policy at every store, (ROP, Q) policy at the DC.
2. ROUTING     - daily vehicle routing: sweep clustering + a choice of
                 sequencing heuristics (naive / nearest-neighbour / 2-opt).
3. SCHEDULING  - truck shift limit, fleet size, overtime, breakdowns and
                 traffic-dependent travel times decide what can be delivered
                 "today" and what is deferred to tomorrow.

Sources of randomness (each has its own random stream so that scenarios can
be compared with Common Random Numbers, i.e. the same "weather" is replayed
under every policy):
    * store demand (lognormal, with a day-of-week pattern and a correlated
      network-wide shock)
    * supplier lead time (lognormal + occasional disruption)
    * daily traffic (speed multiplier)
    * truck breakdowns

Time convention (one tick = one day)
------------------------------------
    1. supplier shipments arrive at the DC
    2. yesterday's truck deliveries arrive at the stores
    3. stores check inventory position and place orders with the DC
    4. DC checks its inventory position and may order from the supplier
    5. DC allocates stock to store orders (most urgent store first)
    6. routes are planned and executed by the fleet (stops may be dropped)
    7. customer demand is realised at the stores (unmet demand is lost)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

# Day-of-week demand multipliers (mean = 1.0).  Index = day % 7.
SEASON = np.array([1.00, 0.95, 0.95, 1.00, 1.10, 1.25, 0.75])
MAX_FLEET = 10          # size of pre-drawn random arrays (upper bound on fleet)
PIPE_PAD = 40           # extra pipeline slots so late supplier orders fit


# --------------------------------------------------------------------------- #
# 1. NETWORK
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Network:
    """Static geography and demand forecast (identical in every scenario)."""
    dc_xy: np.ndarray        # (2,)      DC coordinates in km
    store_xy: np.ndarray     # (n, 2)    store coordinates in km
    mu: np.ndarray           # (n,)      forecast mean daily demand (units)
    dist: np.ndarray         # (n+1,n+1) road distance in km, node 0 = DC
    angle: np.ndarray        # (n+1,)    polar angle of each node around DC
    D: list                  # dist as nested python lists (fast scalar access)


def build_network(seed: int = 2026, n_stores: int = 30, box: float = 100.0,
                  circuity: float = 1.30) -> Network:
    """Random but reproducible network inside a box x box km region.

    circuity converts straight-line distance into road distance (roads are
    never straight; 1.2-1.4 is typical for regional road networks).
    """
    rng = np.random.default_rng(seed)
    dc = np.array([25.0, 25.0])                       # DC on the SW outskirts
    xy = rng.uniform(0.0, box, size=(n_stores, 2))
    mu = np.round(rng.uniform(20, 60, size=n_stores))  # units / day / store
    pts = np.vstack([dc, xy])
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1)) * circuity
    angle = np.arctan2(pts[:, 1] - dc[1], pts[:, 0] - dc[0])
    return Network(dc, xy, mu, dist, angle, dist.tolist())


# --------------------------------------------------------------------------- #
# 2. SCENARIO PARAMETERS
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Scenario:
    """Every operational parameter that a scenario can change."""
    name: str = "Baseline"
    # ---- fleet & scheduling -------------------------------------------------
    fleet_size: int = 4              # trucks owned
    truck_cap: float = 600.0         # units per truck
    shift_hours: float = 10.0        # driver shift length
    base_speed: float = 50.0         # km/h in normal traffic
    service_min: float = 15.0        # minutes unloading per stop
    load_min_per_unit: float = 0.03  # extra minutes per unit unloaded
    plan_speed_factor: float = 1.0   # speed the planner ASSUMES (<1 = buffer)
    routing: str = "opt"             # "naive" | "nn" | "opt"
    p_break: float = 0.02            # P(truck breaks down on a given day)
    # ---- demand -------------------------------------------------------------
    demand_mult: float = 1.0         # actual / forecast demand level
    demand_cv: float = 0.30          # day-to-day coefficient of variation
    demand_corr: float = 0.30        # share of variance common to all stores
    # ---- store inventory policy (s, S) --------------------------------------
    store_ss_days: float = 0.5       # safety stock (days of forecast demand) ON TOP of
                                     # the 2-day protection interval (lead + review)
    store_batch_days: float = 2.0    # S - s in days of forecast demand
    # ---- DC inventory policy (ROP, Q) ---------------------------------------
    dc_ss_days: float = 1.0          # safety stock (days of total demand)
    dc_batch_days: float = 4.0       # order quantity (days of total demand)
    supplier_lt_plan: float = 4.0    # lead time the DC planner assumes (days)
    # ---- supplier behaviour -------------------------------------------------
    supplier_lt_mean: float = 4.0
    supplier_lt_sd: float = 1.0
    p_disrupt: float = 0.0           # P(an order suffers an extra delay)
    disrupt_days: int = 5            # size of that extra delay
    # ---- traffic ------------------------------------------------------------
    traffic_mean: float = 1.0        # mean speed multiplier
    traffic_sd: float = 0.12         # day-to-day sd of speed multiplier
    # ---- costs (currency units) --------------------------------------------
    c_hold_store: float = 0.05       # per unit per day at a store
    c_hold_dc: float = 0.03          # per unit per day at the DC
    c_lost: float = 3.00             # per unit of lost sales
    c_km: float = 1.10               # per km driven
    c_route: float = 150.0           # per truck dispatched (driver + admin)
    c_own: float = 60.0              # per truck owned per day (lease, insurance)
    c_overtime: float = 45.0         # per overtime hour
    c_break: float = 300.0           # per breakdown (tow + repair)
    c_po: float = 250.0              # per supplier purchase order

    def but(self, **kw) -> "Scenario":
        """Return a modified copy (scenarios are immutable)."""
        return replace(self, **kw)


# --------------------------------------------------------------------------- #
# 3. RANDOM NUMBERS (Common Random Numbers)
# --------------------------------------------------------------------------- #
def draw_random(seed: int, T: int, n: int) -> dict:
    """Pre-draw every random input for one replication.

    Because the arrays do not depend on the scenario, two scenarios run with
    the same seed face exactly the same demand shocks, traffic days, supplier
    delays and breakdown dice.  Differences between scenarios are therefore
    caused by the policy / parameter change, not by sampling noise.
    """
    ss = np.random.SeedSequence(seed)
    s_dem, s_sup, s_trf, s_brk, s_ini = ss.spawn(5)   # independent streams
    r_dem, r_sup = np.random.default_rng(s_dem), np.random.default_rng(s_sup)
    r_trf, r_brk = np.random.default_rng(s_trf), np.random.default_rng(s_brk)
    return dict(
        Zc=r_dem.standard_normal(T),                 # network-wide demand shock
        Zi=r_dem.standard_normal((T, n)),            # store-specific shock
        Zl=r_sup.standard_normal((T, 3)),            # supplier lead-time draw
        Ud=r_sup.random((T, 3)),                     # supplier disruption dice
        Zt=r_trf.standard_normal(T),                 # daily traffic
        Zv=r_trf.standard_normal((T, MAX_FLEET)),    # truck-specific speed noise
        Ub=r_brk.random((T, MAX_FLEET)),             # breakdown dice
        Uf=r_brk.random((T, MAX_FLEET)),             # where the breakdown happens
        U0=np.random.default_rng(s_ini).random(n),   # initial store stock level
    )


# --------------------------------------------------------------------------- #
# 4. ROUTING HEURISTICS
# --------------------------------------------------------------------------- #
def route_length(route, D):
    """Total km of a closed tour; `route` already includes depot (0) at ends."""
    return sum(D[route[i]][route[i + 1]] for i in range(len(route) - 1))


def nearest_neighbour(stops, D):
    """Greedy sequencing: always drive to the closest unvisited stop."""
    remaining, cur, seq = list(stops), 0, []
    while remaining:
        nxt = min(remaining, key=lambda j: D[cur][j])
        seq.append(nxt)
        remaining.remove(nxt)
        cur = nxt
    return seq


def two_opt(seq, D):
    """2-opt local search: reverse tour segments while that shortens the tour."""
    tour = [0] + list(seq) + [0]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(tour) - 2):
            for k in range(i + 1, len(tour) - 1):
                a, b, c, d = tour[i - 1], tour[i], tour[k], tour[k + 1]
                if D[a][c] + D[b][d] - D[a][b] - D[c][d] < -1e-9:
                    tour[i:k + 1] = tour[i:k + 1][::-1]
                    improved = True
    return tour[1:-1]


def sequence(stops, D, method):
    """Order the stops of ONE truck according to the routing policy."""
    if method == "naive":                 # manual dispatch: store-ID order
        return sorted(stops)
    seq = nearest_neighbour(stops, D)
    return two_opt(seq, D) if method == "opt" else seq


def planned_hours(seq, qty, net, scn):
    """Shift time the PLANNER expects for a tour (uses plan_speed_factor)."""
    km = route_length([0] + list(seq) + [0], net.D)
    v = scn.base_speed * scn.plan_speed_factor
    units = sum(qty[j] for j in seq)
    return km / v + len(seq) * scn.service_min / 60 + units * scn.load_min_per_unit / 60


def plan_routes(nodes_by_priority, qty, net, scn):
    """Assign today's orders to trucks.

    * "naive": fill trucks in store-ID order (no geography at all).
    * otherwise: SWEEP clustering - sort stores by polar angle around the DC,
      start the sweep at the most urgent store, and add stores to a truck
      until capacity or planned shift length would be exceeded.
    Stores that do not fit into the available trucks are deferred.
    Returns (routes, deferred) where routes is a list of lists of node ids.
    """
    nodes = list(nodes_by_priority)
    if not nodes:
        return [], []
    if scn.routing == "naive":
        order = sorted(nodes)
    else:
        order = sorted(nodes, key=lambda j: net.angle[j])
        k = order.index(nodes[0])               # rotate: most urgent store first
        order = order[k:] + order[:k]

    routes, cur, load, deferred, i = [], [], 0.0, [], 0
    while i < len(order):
        j = order[i]
        trial = cur + [j]
        if cur and (load + qty[j] > scn.truck_cap or
                    planned_hours(sequence(trial, net.D, scn.routing), qty, net, scn)
                    > scn.shift_hours):
            routes.append(cur)                  # close this truck
            cur, load = [], 0.0
            if len(routes) >= scn.fleet_size:   # no trucks left -> defer rest
                deferred = order[i:]
                break
            continue                            # retry j on a fresh truck
        cur, load, i = trial, load + qty[j], i + 1
    if cur:
        routes.append(cur)
    return routes, deferred


def execute_route(seq, qty, net, scn, speed, broken, frac):
    """Drive one planned tour under ACTUAL conditions.

    A stop is only served if the truck can reach it before the shift ends;
    otherwise the remaining stops are dropped (goods return to the DC).  A
    breakdown truncates the tour after a random fraction of its stops.
    Returns (served_nodes, km, overtime_hours).
    """
    D, t, pos, km, served = net.D, 0.0, 0, 0.0, []
    max_stops = int(frac * len(seq)) if broken else len(seq)
    for idx, j in enumerate(seq):
        if idx >= max_stops:
            break
        leg = D[pos][j]
        arrive = t + leg / speed
        if arrive > scn.shift_hours:
            break
        t = arrive + scn.service_min / 60 + qty[j] * scn.load_min_per_unit / 60
        km += leg
        pos = j
        served.append(j)
    km += D[pos][0]
    t += D[pos][0] / speed
    return served, km, max(0.0, t - scn.shift_hours)


# --------------------------------------------------------------------------- #
# 5. THE SIMULATION
# --------------------------------------------------------------------------- #
def _lead_times(scn, rnd, T):
    """Supplier lead time (days) for the k-th order placed on each day."""
    m, s = scn.supplier_lt_mean, scn.supplier_lt_sd
    sig2 = math.log(1 + (s / m) ** 2)
    lt = np.exp(math.log(m) - sig2 / 2 + math.sqrt(sig2) * rnd["Zl"])
    lt = np.maximum(1, np.rint(lt))
    lt = lt + np.where(rnd["Ud"] < scn.p_disrupt, scn.disrupt_days, 0)
    return np.minimum(lt, PIPE_PAD - 5).astype(int)


def simulate(net: Network, scn: Scenario, rnd: dict, warmup: int = 20,
             horizon: int = 100, return_daily: bool = False) -> dict:
    """Run ONE replication and return a dict of KPIs (measured after warm-up)."""
    T, n, mu = warmup + horizon, len(net.mu), net.mu
    cap = scn.truck_cap

    # ---- exogenous inputs ---------------------------------------------------
    sigma = math.sqrt(math.log(1 + scn.demand_cv ** 2))
    shock = (math.sqrt(scn.demand_corr) * rnd["Zc"][:T, None]
             + math.sqrt(1 - scn.demand_corr) * rnd["Zi"][:T])
    season = SEASON[np.arange(T) % 7][:, None]
    demand = np.rint(mu * season * scn.demand_mult * np.exp(sigma * shock - sigma ** 2 / 2))
    traffic = np.clip(scn.traffic_mean + scn.traffic_sd * rnd["Zt"][:T], 0.35, 1.30)
    lead = _lead_times(scn, rnd, T)

    # ---- policy parameters (based on the FORECAST, not on actual demand) ----
    # Seasonal (s, S): a store must hold enough to cover today's AND tomorrow's
    # forecast demand (1-day delivery + daily review) plus safety stock.
    nxt = SEASON[(np.arange(T) + 1) % 7]
    d_tot = mu.sum()
    rop = d_tot * (scn.supplier_lt_plan + 1 + scn.dc_ss_days)   # DC reorder point
    q_dc = math.ceil(d_tot * scn.dc_batch_days)

    # ---- state --------------------------------------------------------------
    s0 = mu * (SEASON[0] + SEASON[1] + scn.store_ss_days)
    store_inv = np.rint((s0 + mu * scn.store_batch_days) * (0.6 + 0.4 * rnd["U0"]))
    dc_inv = rop + q_dc / 2
    backlog = np.zeros(n)           # open store orders waiting at the DC
    t0 = np.full(n, -1)             # day the oldest open order was placed
    incoming = np.zeros(n)          # delivered yesterday, arrives this morning
    pipeline = np.zeros(T + PIPE_PAD)
    on_order = 0.0
    init_store, init_dc = store_inv.sum(), dc_inv
    delivered_all = received_all = sales_all = 0.0

    # ---- KPI accumulators (measured days only) -----------------------------
    k = dict(demand=0.0, sales=0.0, lost=0.0, sd_events=0, km=0.0, routes=0,
             stops=0, aborted=0, load=0.0, ot=0.0, breaks=0, po=0, ship=0.0,
             lt_sum=0.0, ontime=0.0, dc_short_days=0, inv_store=0.0, inv_dc=0.0,
             deferred=0)
    cost = dict(hold_store=0.0, hold_dc=0.0, stockout=0.0, distance=0.0,
                route_fixed=0.0, fleet_own=0.0, overtime=0.0, breakdown=0.0,
                ordering=0.0)
    daily = dict(dem=[], lost=[], dc_inv=[], backlog=[]) if return_daily else None

    for t in range(T):
        meas = t >= warmup
        # 1. supplier receipts
        dc_inv += pipeline[t]; on_order -= pipeline[t]; received_all += pipeline[t]
        # 2. yesterday's deliveries reach the stores
        store_inv += incoming
        incoming = np.zeros(n)
        # 3. stores place orders (s, S) on inventory position = on-hand + open orders
        s_pt = mu * (SEASON[t % 7] + nxt[t] + scn.store_ss_days)
        S_up = s_pt + mu * scn.store_batch_days
        ip = store_inv + backlog
        need = ip <= s_pt
        if need.any():
            q = np.where(need, np.ceil(S_up - ip), 0.0)
            t0 = np.where((backlog == 0) & (q > 0), t, t0)
            backlog = backlog + q
        # 4. DC orders from the supplier (ROP, Q)
        dc_ip, kk, n_po = dc_inv + on_order - backlog.sum(), 0, 0
        while dc_ip <= rop and kk < 3:
            arr = t + int(lead[t, kk])
            pipeline[arr] += q_dc; on_order += q_dc; dc_ip += q_dc
            kk += 1; n_po += 1
        # 5. allocate DC stock: stores with the lowest days-of-cover go first
        cand = np.nonzero(backlog > 0)[0]
        qty, short, prio = {}, False, []
        if cand.size:
            order = cand[np.argsort(store_inv[cand] / mu[cand], kind="stable")]
            stock = dc_inv
            for i in order:
                want = min(backlog[i], cap)
                q = min(want, stock)
                if q > 0:
                    qty[i + 1] = q; prio.append(i + 1); stock -= q
                if q < want:
                    short = True
        # 6. plan and execute routes
        routes, deferred = plan_routes(prio, qty, net, scn)
        km_d = ot_d = 0.0
        n_routes = n_stops = n_abort = n_break = 0
        load_d = 0.0
        for r, route in enumerate(routes):
            seq = sequence(route, net.D, scn.routing)
            speed = scn.base_speed * traffic[t] * float(np.clip(1 + 0.05 * rnd["Zv"][t, r], 0.8, 1.2))
            broken = bool(rnd["Ub"][t, r] < scn.p_break)
            served, km, ot = execute_route(seq, qty, net, scn, speed, broken, rnd["Uf"][t, r])
            km_d += km; ot_d += ot; n_routes += 1; n_stops += len(seq)
            n_abort += len(seq) - len(served); n_break += broken
            for j in served:
                i, q = j - 1, qty[j]
                incoming[i] += q; backlog[i] -= q; dc_inv -= q
                delivered_all += q; load_d += q
                if meas:
                    lt = t + 1 - t0[i]            # order-to-shelf lead time
                    k["lt_sum"] += q * lt; k["ship"] += q
                    k["ontime"] += q * (lt <= 1)
                if backlog[i] == 0:
                    t0[i] = -1
        # 7. demand realised
        d = demand[t]
        sales = np.minimum(store_inv, d)
        lost = d - sales
        store_inv = store_inv - sales
        sales_all += sales.sum()

        if return_daily:
            daily["dem"].append(d.sum()); daily["lost"].append(lost.sum())
            daily["dc_inv"].append(dc_inv); daily["backlog"].append(backlog.sum())
        if not meas:
            continue
        # ---- bookkeeping ----------------------------------------------------
        k["demand"] += d.sum(); k["sales"] += sales.sum(); k["lost"] += lost.sum()
        k["sd_events"] += int((lost > 0).sum()); k["km"] += km_d; k["routes"] += n_routes
        k["stops"] += n_stops; k["aborted"] += n_abort; k["load"] += load_d
        k["ot"] += ot_d; k["breaks"] += n_break; k["po"] += n_po
        k["dc_short_days"] += int(short); k["deferred"] += len(deferred)
        k["inv_store"] += store_inv.sum(); k["inv_dc"] += dc_inv
        cost["hold_store"] += store_inv.sum() * scn.c_hold_store
        cost["hold_dc"] += dc_inv * scn.c_hold_dc
        cost["stockout"] += lost.sum() * scn.c_lost
        cost["distance"] += km_d * scn.c_km
        cost["route_fixed"] += n_routes * scn.c_route
        cost["fleet_own"] += scn.fleet_size * scn.c_own
        cost["overtime"] += ot_d * scn.c_overtime
        cost["breakdown"] += n_break * scn.c_break
        cost["ordering"] += n_po * scn.c_po

    # ---- conservation checks (unit balance must close exactly) -------------
    err_store = abs(init_store + delivered_all - sales_all - store_inv.sum() - incoming.sum())
    err_dc = abs(init_dc + received_all - delivered_all - dc_inv)

    H = horizon
    out = dict(
        fill_rate=k["sales"] / k["demand"],
        lost_units_day=k["lost"] / H,
        stockout_store_days=k["sd_events"] / (n * H),
        on_time=(k["ontime"] / k["ship"]) if k["ship"] else np.nan,
        lead_time=(k["lt_sum"] / k["ship"]) if k["ship"] else np.nan,
        km_day=k["km"] / H,
        trucks_day=k["routes"] / H,
        load_factor=(k["load"] / (k["routes"] * cap)) if k["routes"] else np.nan,
        overtime_h_day=k["ot"] / H,
        aborted_pct=100 * k["aborted"] / max(1, k["stops"]),
        breakdowns=k["breaks"],
        dc_short_days_pct=100 * k["dc_short_days"] / H,
        deferred_stops_day=k["deferred"] / H,
        inv_store_avg=k["inv_store"] / H,
        inv_dc_avg=k["inv_dc"] / H,
        cons_err=max(err_store, err_dc),
    )
    total = sum(cost.values())
    out["cost_day"] = total / H
    out["cost_per_unit"] = total / k["demand"]
    for name, v in cost.items():
        out["c_" + name] = v / H
    if return_daily:
        out["daily"] = {a: np.array(b) for a, b in daily.items()}
    return out


def run_one(net, scn, seed, warmup=20, horizon=100, return_daily=False):
    """Convenience wrapper: draw random inputs for `seed` and simulate."""
    rnd = draw_random(seed, warmup + horizon, len(net.mu))
    return simulate(net, scn, rnd, warmup, horizon, return_daily)


if __name__ == "__main__":                       # quick smoke test
    import time
    net = build_network()
    t = time.time()
    res = run_one(net, Scenario(), seed=1)
    print({a: round(b, 3) for a, b in res.items() if a != "daily"})
    print("seconds:", round(time.time() - t, 3))
