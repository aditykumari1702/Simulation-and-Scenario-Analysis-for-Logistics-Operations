# Logistics Simulation and Scenario Analysis

A Monte Carlo simulation of a regional distribution network, built in Python for the Week 5 task *Simulation and Scenario Analysis for Logistics Operations*. One distribution centre (DC) supplies 30 retail stores every day with a fleet of capacity-limited trucks, and is itself replenished by an external supplier.

The model puts three logistics decision areas in one system so that their interactions show up:

| Area | What is modelled |
|---|---|
| **Inventory** | (s, S) policy at each store, (ROP, Q) policy at the DC, lost sales, backlogged DC orders |
| **Routing** | Sweep clustering plus three sequencing methods: naive (store-ID order), nearest neighbour, nearest neighbour + 2-opt |
| **Scheduling** | Fleet size, truck capacity, driver shift limit, overtime, breakdowns, traffic-dependent travel times |

Demand, supplier lead time, traffic and breakdowns are random. Scenarios are compared with common random numbers, so every scenario faces the same sequence of random events.

## Repository contents

```
logistics_sim.py          The simulation model (network, scenario parameters, routing, daily loop, KPIs)
run_experiments.py        All experiments and statistics; writes raw results to results/
make_figures.py           Builds figures/ and results/tables.json from results/
build_report.js           Assembles the Word report from results, figures and source code
Logistics_Simulation_Report.docx   The final report (38 pages)
results/                  CSV/JSON output of the experiments
figures/                  PNG charts used in the report
```

## Requirements

- Python 3.9+ with `numpy`, `pandas`, `scipy`, `matplotlib`
- Node.js with the `docx` npm package (only needed to rebuild the Word report)

```bash
pip install numpy pandas scipy matplotlib
npm install docx        # optional, for build_report.js
```

## Quick start

Run a single replication of the baseline scenario:

```python
from logistics_sim import build_network, Scenario, run_one

net = build_network()                         # fixed 30-store network (seed 2026)
print(run_one(net, Scenario(), seed=1))       # baseline KPIs
print(run_one(net, Scenario(fleet_size=3, traffic_mean=0.65), seed=1))   # a what-if
```

Define a new scenario by copying the baseline and changing parameters:

```python
stress = Scenario().but(name="My stress case", demand_mult=1.25,
                        supplier_lt_mean=7.0, supplier_lt_sd=3.0, p_disrupt=0.10)
```

Reproduce all results, figures and the report:

```bash
python3 run_experiments.py     # about 3 minutes on 2 cores -> results/
python3 make_figures.py        # -> figures/ and results/tables.json
node build_report.js           # -> Logistics_Simulation_Report.docx
```

All experiments are seeded, so reruns reproduce the same numbers.

## Model overview

One tick is one day. Each day, in order:

1. Supplier shipments arrive at the DC.
2. Yesterday's truck deliveries reach the stores.
3. Stores check inventory position and order up to S if at or below s.
4. The DC orders from the supplier if its inventory position is at or below the reorder point.
5. The DC allocates stock to open store orders, lowest days of cover first.
6. Routes are planned (at the planned speed) and executed (at the day's actual speed). Stops not reached before the shift ends are dropped; breakdowns truncate a route.
7. Customer demand is realised; unmet demand is lost.

Policies are computed from the forecast, not from realised demand, so a scenario that changes real demand or supplier behaviour without re-planning exposes how stale parameters hurt.

**Randomness:** lognormal demand with a day-of-week pattern and a correlated network-wide shock; lognormal supplier lead time with optional disruptions; daily traffic speed multiplier; per-truck daily breakdown chance.

**KPIs:** fill rate, next-day delivery share, total cost per day (holding, lost sales, distance, dispatch, fleet ownership, overtime, breakdowns, ordering), kilometres, load factor, stops not served, overtime hours, DC shortage days.

## Experiments

| # | Experiment | Replications |
|---|---|---|
| 0 | Verification: unit balance, deterministic case, no-fleet case, heuristics versus brute-force optimum | various |
| 1-2 | Warm-up analysis and convergence | 200 / 1000 |
| 3 | 12 scenarios (S0 baseline to S11 stress with naive routing), paired t-tests with Holm correction | 300 each |
| 4 | Routing method x traffic factorial | 300 per cell |
| 5 | Fleet size (2-7) x store safety stock (0-2 days) grid under moderate stress | 100 per cell |
| 6 | One-at-a-time sensitivity (8 parameters) | 150 per setting |
| 7 | 2^4 factorial of four mitigation levers under combined stress | 200 per cell |

Each run simulates 120 days; the first 20 are discarded as warm-up.

## Key results

- **Baseline:** fill rate 99.4%, cost about 1,610 per day, 97.8% of units delivered next day. Transport is about 64% of cost.
- **What hurts service most:** supplier delays (-11.6 percentage points of fill rate), demand surge (-5.1) and demand volatility (-3.7). Severe congestion costs only -0.5 pp of fill rate but raises cost 5.6% and overtime.
- **Routing:** naive dispatch costs 18% more than sweep + nearest neighbour + 2-opt in normal traffic and 25% more in congestion. 2-opt adds about 2% over nearest neighbour.
- **Fleet:** two trucks cannot cover daily demand and service collapses to about 74%. Beyond four trucks, extra trucks add cost for almost no fill-rate gain.
- **Combined stress:** fill rate falls to 75%. Re-planning the DC reorder point for the real supplier lead time is the strongest lever (about +15 pp fill rate, about -339 cost per day); more store safety stock is second; an extra truck helps little; a planning time buffer has no measurable service effect.

See the report for tables, confidence intervals, effect sizes and discussion.

## Limitations

- Parameters are illustrative, not calibrated to a real company. Relative comparisons between scenarios are more reliable than absolute values.
- One DC, one product, identical trucks, one delivery wave per day, no store time windows, a single traffic factor for the whole region, and one fixed random network.
- Routing uses heuristics, not an exact vehicle-routing solver.
- The mitigation that re-plans the DC assumes the planner learns the true supplier lead time immediately, which overstates the benefit when detection is slow.

## Possible extensions

Calibrate to real order and GPS data; add time windows and late-delivery penalties; multiple products and echelons; adaptive policies that estimate lead time and demand online; a stronger vehicle-routing solver.
