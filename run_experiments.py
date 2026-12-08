"""
run_experiments.py
==================
Runs every experiment reported in the write-up and saves raw results to
./results as CSV / JSON:

    0. Verification   - unit-balance check, deterministic sanity case,
                        2-opt/NN versus brute-force optimal tours
    1. Warm-up        - daily fill rate averaged over replications
    2. Convergence    - how many replications are enough?
    3. Scenarios      - 12 what-if scenarios x N_REPS replications (CRN)
    4. Routing x traffic factorial
    5. Fleet size x safety-stock grid under a stress case
    6. One-at-a-time sensitivity (tornado)
    7. 2^4 factorial of mitigation levers under the combined stress case

Usage:  python run_experiments.py
"""
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from logistics_sim import (Scenario, build_network, draw_random, nearest_neighbour,
                           route_length, run_one, simulate, two_opt)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

N_REPS = 300            # replications per scenario
WARMUP, HORIZON = 20, 100
BASE_SEED = 10_000      # replication r uses seed BASE_SEED + r (same for every scenario)
NET = build_network()   # one fixed network for all experiments

# --------------------------------------------------------------------------- #
# Scenario definitions
# --------------------------------------------------------------------------- #
BASE = Scenario(name="S0 Baseline")

# "Stress" = a bad-but-plausible combination of the three external shocks.
STRESS = dict(demand_mult=1.25, demand_cv=0.40,
              supplier_lt_mean=7.0, supplier_lt_sd=3.0, p_disrupt=0.10,
              traffic_mean=0.70, traffic_sd=0.20)

# The four mitigation levers tested in section 7 (and bundled in scenario S10):
MITIGATION = dict(fleet_size=5,            # A: one extra truck
                  store_ss_days=1.5,       # B: more safety stock at the stores
                  supplier_lt_plan=7.0,    # C: re-plan the DC reorder point for the real
                  dc_ss_days=2.5,          #    (longer) supplier lead time
                  plan_speed_factor=0.70)  # D: traffic-aware route planning (time buffer)

SCENARIOS = [
    BASE,
    BASE.but(name="S1 Demand surge +25%", demand_mult=1.25, demand_cv=0.40),
    BASE.but(name="S2 High demand volatility", demand_cv=0.60),
    BASE.but(name="S3 Supplier disruption", supplier_lt_mean=7.0, supplier_lt_sd=3.0, p_disrupt=0.10),
    BASE.but(name="S4 Traffic congestion", traffic_mean=0.65, traffic_sd=0.20),
    BASE.but(name="S5 Smaller fleet (3)", fleet_size=3),
    BASE.but(name="S6 Larger fleet (6)", fleet_size=6),
    BASE.but(name="S7 Higher safety stock", store_ss_days=1.5, dc_ss_days=2.5),
    BASE.but(name="S8 Naive routing", routing="naive"),
    BASE.but(name="S9 Combined stress", **STRESS),
    BASE.but(name="S10 Stress + mitigation", **{**STRESS, **MITIGATION}),
    BASE.but(name="S11 Stress, no mitigation, naive routing", routing="naive", **STRESS),
]


# --------------------------------------------------------------------------- #
# Parallel execution helpers
# --------------------------------------------------------------------------- #
def _job(args):
    label, scn, rep, daily = args
    res = run_one(NET, scn, BASE_SEED + rep, WARMUP, HORIZON, return_daily=daily)
    res["label"], res["rep"] = label, rep
    return res


def run_batch(jobs, desc):
    t = time.time()
    with Pool(2) as pool:
        out = pool.map(_job, jobs, chunksize=50)
    print(f"  {desc}: {len(jobs)} runs in {time.time() - t:.1f}s", flush=True)
    return out


def to_df(rows):
    return pd.DataFrame([{k: v for k, v in r.items() if k != "daily"} for r in rows])


# --------------------------------------------------------------------------- #
# 0. Verification
# --------------------------------------------------------------------------- #
def verification():
    print("0. verification", flush=True)
    v = {}
    # (a) unit balance must close in every run of every scenario type
    errs = [run_one(NET, s, BASE_SEED + r)["cons_err"] for s in SCENARIOS for r in range(20)]
    v["max_conservation_error"] = float(np.max(errs))
    # (b) deterministic case: no randomness -> service must be (almost) perfect
    det = BASE.but(demand_cv=0.0, traffic_sd=0.0, p_break=0.0, supplier_lt_sd=1e-6)
    r = [run_one(NET, det, BASE_SEED + i)["fill_rate"] for i in range(10)]
    v["deterministic_fill_rate"] = float(np.mean(r))
    # (c) zero trucks -> store stock runs out and service collapses
    v["no_fleet_fill_rate"] = float(np.mean(
        [run_one(NET, BASE.but(fleet_size=0), BASE_SEED + i)["fill_rate"] for i in range(30)]))
    # (d) routing heuristics versus brute-force optimum on 7-stop tours
    rng = np.random.default_rng(7)
    gaps = {"naive": [], "nn": [], "opt": []}
    for _ in range(200):
        stops = list(rng.choice(np.arange(1, len(NET.mu) + 1), 7, replace=False))
        best = min(route_length([0] + list(p) + [0], NET.D) for p in itertools.permutations(stops))
        cands = {"naive": sorted(stops), "nn": nearest_neighbour(stops, NET.D)}
        cands["opt"] = two_opt(cands["nn"], NET.D)
        for m, seq in cands.items():
            gaps[m].append(100 * (route_length([0] + list(seq) + [0], NET.D) / best - 1))
    v["tour_gap_pct"] = {m: dict(mean=float(np.mean(g)), p95=float(np.percentile(g, 95)),
                                 pct_optimal=float(100 * np.mean(np.array(g) < 1e-6)))
                         for m, g in gaps.items()}
    json.dump(v, open(f"{OUT}/verification.json", "w"), indent=2)
    print("  ", json.dumps(v)[:300])


# --------------------------------------------------------------------------- #
# 1-2. Warm-up and convergence
# --------------------------------------------------------------------------- #
def warmup_and_convergence():
    print("1-2. warm-up & convergence", flush=True)
    # warm-up: horizon is long, warm-up=0 so the transient is visible
    jobs = [("warm", BASE, r, True) for r in range(200)]
    t = time.time()
    rows = []
    for _, scn, r, _ in jobs:
        rnd = draw_random(BASE_SEED + r, 160, len(NET.mu))
        rows.append(simulate(NET, scn, rnd, warmup=0, horizon=160, return_daily=True)["daily"])
    dem = np.mean([d["dem"] for d in rows], axis=0)
    lost = np.mean([d["lost"] for d in rows], axis=0)
    dc = np.mean([d["dc_inv"] for d in rows], axis=0)
    pd.DataFrame(dict(day=np.arange(160), demand=dem, lost=lost, dc_inv=dc)).to_csv(
        f"{OUT}/warmup.csv", index=False)
    print(f"  warm-up runs {time.time() - t:.1f}s")
    # convergence: 1000 baseline replications, running mean and CI half-width
    rows = run_batch([("conv", BASE, r, False) for r in range(1000)], "convergence")
    df = to_df(rows).sort_values("rep")
    df[["rep", "fill_rate", "cost_day"]].to_csv(f"{OUT}/convergence.csv", index=False)


# --------------------------------------------------------------------------- #
# 3. Scenario comparison
# --------------------------------------------------------------------------- #
def scenarios():
    print("3. scenarios", flush=True)
    jobs = [(s.name, s, r, False) for s in SCENARIOS for r in range(N_REPS)]
    df = to_df(run_batch(jobs, "scenarios"))
    df.to_csv(f"{OUT}/scenario_runs.csv", index=False)

    metrics = ["fill_rate", "cost_day", "cost_per_unit", "on_time", "lead_time", "km_day",
               "trucks_day", "load_factor", "aborted_pct", "overtime_h_day",
               "dc_short_days_pct", "stockout_store_days", "inv_store_avg", "inv_dc_avg"]
    rows = []
    for s in SCENARIOS:
        d = df[df.label == s.name]
        row = {"scenario": s.name}
        for m in metrics:
            x = d[m].dropna().to_numpy()
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            row.update({f"{m}_mean": x.mean(), f"{m}_ci": h, f"{m}_sd": x.std(ddof=1),
                        f"{m}_p5": np.percentile(x, 5), f"{m}_p95": np.percentile(x, 95)})
        row["prob_fill_below_95"] = float((d.fill_rate < 0.95).mean())
        row["prob_fill_below_90"] = float((d.fill_rate < 0.90).mean())
        for c in [c for c in d.columns if c.startswith("c_")]:
            row[c] = d[c].mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUT}/scenario_summary.csv", index=False)

    # paired comparison against the baseline (common random numbers => paired t-test)
    base = df[df.label == BASE.name].sort_values("rep")
    paired = []
    for s in SCENARIOS[1:]:
        d = df[df.label == s.name].sort_values("rep")
        for m in ["fill_rate", "cost_day"]:
            diff = d[m].to_numpy() - base[m].to_numpy()
            t_stat, p = stats.ttest_rel(d[m], base[m])
            paired.append(dict(scenario=s.name, metric=m, mean_diff=diff.mean(),
                               ci=stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)),
                               pct_diff=100 * diff.mean() / base[m].mean(),
                               cohens_dz=diff.mean() / diff.std(ddof=1), t=t_stat, p=p))
    pr = pd.DataFrame(paired)
    # Holm-Bonferroni correction within each metric
    pr["p_holm"] = np.nan
    for m, g in pr.groupby("metric"):
        order = g.p.sort_values().index
        k = len(order)
        adj = np.maximum.accumulate([min(1.0, g.p[i] * (k - j)) for j, i in enumerate(order)])
        pr.loc[order, "p_holm"] = adj
    pr.to_csv(f"{OUT}/scenario_paired.csv", index=False)

    # one illustrative trajectory (same seed) for the time-series figure
    traj = {}
    for s in (SCENARIOS[0], SCENARIOS[3], SCENARIOS[9], SCENARIOS[10]):
        r = run_one(NET, s, BASE_SEED + 3, WARMUP, HORIZON, return_daily=True)["daily"]
        traj[s.name] = {k: v[WARMUP:].tolist() for k, v in r.items()}
    json.dump(traj, open(f"{OUT}/trajectories.json", "w"))


# --------------------------------------------------------------------------- #
# 4. Routing x traffic factorial
# --------------------------------------------------------------------------- #
def routing_factorial():
    print("4. routing x traffic", flush=True)
    jobs = []
    for method, (tname, tm, ts) in itertools.product(
            ["naive", "nn", "opt"],
            [("Normal traffic", 1.0, 0.12), ("Congested traffic", 0.65, 0.20)]):
        scn = BASE.but(name=f"{method}|{tname}", routing=method, traffic_mean=tm, traffic_sd=ts)
        jobs += [(scn.name, scn, r, False) for r in range(N_REPS)]
    df = to_df(run_batch(jobs, "routing"))
    df[["method", "traffic"]] = df.label.str.split("|", expand=True)
    df.to_csv(f"{OUT}/routing_runs.csv", index=False)


# --------------------------------------------------------------------------- #
# 5. Fleet size x safety stock grid under stress
# --------------------------------------------------------------------------- #
GRID_STRESS = dict(demand_mult=1.15, demand_cv=0.35, supplier_lt_mean=5.5, supplier_lt_sd=2.0,
                   p_disrupt=0.05, traffic_mean=0.80, traffic_sd=0.15)


def grid():
    print("5. fleet x safety-stock grid", flush=True)
    fleets, sss = [2, 3, 4, 5, 6, 7], [0.0, 0.5, 1.0, 1.5, 2.0]
    jobs = []
    for f, ss in itertools.product(fleets, sss):
        # DC safety stock scales with the store safety stock (2x; 0.5 -> 1.0 = baseline)
        scn = BASE.but(name=f"{f}|{ss}", fleet_size=f, store_ss_days=ss,
                       dc_ss_days=2.0 * ss, plan_speed_factor=0.85, supplier_lt_plan=5.5,
                       **GRID_STRESS)
        jobs += [(scn.name, scn, r, False) for r in range(100)]
    df = to_df(run_batch(jobs, "grid"))
    df[["fleet", "ss"]] = df.label.str.split("|", expand=True).astype(float)
    df.to_csv(f"{OUT}/grid_runs.csv", index=False)


# --------------------------------------------------------------------------- #
# 6. One-at-a-time sensitivity
# --------------------------------------------------------------------------- #
TORNADO = [  # (label, parameter, favourable value, adverse value)
    ("Demand level (x forecast)", "demand_mult", 0.90, 1.30),
    ("Demand volatility (CV)", "demand_cv", 0.15, 0.60),
    ("Supplier lead time (days)", "supplier_lt_mean", 3.0, 8.0),
    ("Traffic speed (x normal)", "traffic_mean", 1.00, 0.60),
    ("Truck breakdown prob.", "p_break", 0.0, 0.10),
    ("Truck capacity (units)", "truck_cap", 800.0, 300.0),
    ("Shift length (hours)", "shift_hours", 12.0, 8.0),
    ("Store safety stock (days)", "store_ss_days", 1.5, 0.0),
]


def tornado():
    print("6. tornado", flush=True)
    jobs = [("base", BASE, r, False) for r in range(150)]
    for lab, p, lo, hi in TORNADO:
        for tag, val in (("fav", lo), ("adv", hi)):
            scn = BASE.but(**{p: val})
            jobs += [(f"{lab}|{tag}|{val}", scn, r, False) for r in range(150)]
    df = to_df(run_batch(jobs, "tornado"))
    df.to_csv(f"{OUT}/tornado_runs.csv", index=False)


# --------------------------------------------------------------------------- #
# 7. 2^4 factorial design of mitigation levers under the combined stress case
# --------------------------------------------------------------------------- #
LEVERS = {  # lever -> parameters switched on when the lever is "high"
    "A_fleet": dict(fleet_size=5),
    "B_store_ss": dict(store_ss_days=1.5),
    "C_dc_replan": dict(supplier_lt_plan=7.0, dc_ss_days=2.5),
    "D_time_buffer": dict(plan_speed_factor=0.70),
}


def mitigation_factorial():
    print("7. mitigation factorial", flush=True)
    names = list(LEVERS)
    jobs, codes = [], {}
    for combo in itertools.product([0, 1], repeat=4):
        kw = dict(STRESS)
        for on, nm in zip(combo, names):
            if on:
                kw.update(LEVERS[nm])
        label = "".join(map(str, combo))
        codes[label] = combo
        jobs += [(label, BASE.but(name=label, **kw), r, False) for r in range(200)]
    df = to_df(run_batch(jobs, "factorial"))
    for i, nm in enumerate(names):
        df[nm] = df.label.map(lambda l: codes[l][i])
    df.to_csv(f"{OUT}/factorial_runs.csv", index=False)

    # effect estimation with +/-1 coding; saturated model so the residual
    # variance is the pooled within-cell (replication) variance.
    rows = []
    X = df[names].to_numpy() * 2 - 1
    for resp in ["fill_rate", "cost_day"]:
        y = df[resp].to_numpy()
        cell_var = df.groupby("label")[resp].var(ddof=1).mean()
        N = len(df)
        for r in range(1, 5):
            for idx in itertools.combinations(range(4), r):
                contrast = np.prod(X[:, idx], axis=1)
                eff = 2 * np.mean(y * contrast)          # change from low to high
                se = 2 * np.sqrt(cell_var / N)
                t_stat = eff / se
                p = 2 * stats.t.sf(abs(t_stat), N - 16)
                rows.append(dict(response=resp, term=" x ".join(names[i] for i in idx),
                                 order=r, effect=eff, se=se, t=t_stat, p=p))
    pd.DataFrame(rows).to_csv(f"{OUT}/factorial_effects.csv", index=False)


if __name__ == "__main__":
    t0 = time.time()
    verification()
    warmup_and_convergence()
    scenarios()
    routing_factorial()
    grid()
    tornado()
    mitigation_factorial()
    print(f"done in {time.time() - t0:.0f}s")
