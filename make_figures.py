"""
make_figures.py
===============
Builds every figure and summary table used in the report from the raw
results written by run_experiments.py.  Output: ./figures/*.png and
./results/tables.json (numbers quoted in the write-up).

Colour: one validated categorical palette (blue, orange, aqua, yellow, magenta
in fixed order), single-hue sequential ramps for magnitude, text in neutral
inks, thin marks, recessive grid.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from logistics_sim import Scenario, build_network, nearest_neighbour, plan_routes, route_length, sequence

HERE = os.path.dirname(os.path.abspath(__file__))
R, F = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(F, exist_ok=True)

# ---- palette (validated reference palette, light surface) ------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

SHORT = {
    "S0 Baseline": "S0 Baseline", "S1 Demand surge +25%": "S1 Demand surge +25%",
    "S2 High demand volatility": "S2 Volatile demand", "S3 Supplier disruption": "S3 Supplier disruption",
    "S4 Traffic congestion": "S4 Traffic congestion", "S5 Smaller fleet (3)": "S5 Fleet of 3 trucks",
    "S6 Larger fleet (6)": "S6 Fleet of 6 trucks", "S7 Higher safety stock": "S7 Higher safety stock",
    "S8 Naive routing": "S8 Naive routing", "S9 Combined stress": "S9 Combined stress",
    "S10 Stress + mitigation": "S10 Stress + mitigation",
    "S11 Stress, no mitigation, naive routing": "S11 Stress + naive routing",
}


def save(fig, name):
    fig.savefig(os.path.join(F, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


net = build_network()
summ = pd.read_csv(f"{R}/scenario_summary.csv")
runs = pd.read_csv(f"{R}/scenario_runs.csv")
order = list(summ.scenario)
labels = [SHORT[s] for s in order]
tables = {}

# =========================================================================== #
# Fig 1  network + route plans produced by the three routing policies
# =========================================================================== #
rng = np.random.default_rng(11)
nodes = [int(x) for x in rng.choice(np.arange(1, 31), 14, replace=False)]
qty = {j: float(rng.integers(70, 140)) for j in nodes}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharex=True, sharey=True)
cols = [BLUE, ORANGE, AQUA, MAGENTA]
tour_km = {}
for ax, (m, title) in zip(axes, [("naive", "Naive (store-ID order)"), ("nn", "Sweep + nearest nbr."),
                                 ("opt", "Sweep + NN + 2-opt")]):
    scn = Scenario(routing=m, fleet_size=6)
    routes, _ = plan_routes(nodes, qty, net, scn)
    km = 0
    for c, rt in zip(cols, routes):
        seq = sequence(rt, net.D, m)
        pts = [net.dc_xy] + [net.store_xy[j - 1] for j in seq] + [net.dc_xy]
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], "-", color=c, lw=1.6, zorder=2)
        km += route_length([0] + seq + [0], net.D)
    for j in range(1, 31):
        on = j in nodes
        ax.scatter(*net.store_xy[j - 1], s=22 if on else 12, color=INK if on else "#bbbbbb", zorder=3,
                   edgecolor="white", linewidth=0.8)
    ax.scatter(*net.dc_xy, marker="*", s=170, color=INK, zorder=4, edgecolor="white", linewidth=0.8)
    ax.set_title(f"{title}\n{len(routes)} trucks, {km:.0f} km", fontsize=7.5)
    ax.set_xlabel("x (km)")
    ax.set_aspect("equal")
    tour_km[m] = (len(routes), km)
axes[0].set_ylabel("y (km)")
fig.legend(handles=[Line2D([], [], marker="*", color=INK, ls="", ms=11, label="Distribution centre"),
                    Line2D([], [], marker="o", color=INK, ls="", ms=5, label="Store with an order today"),
                    Line2D([], [], marker="o", color="#bbbbbb", ls="", ms=5, label="Store, no order today"),
                    Line2D([], [], color=BLUE, lw=1.6, label="One line colour per truck")],
           loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.04))
save(fig, "fig1_routing_maps.png")
tables["route_demo"] = {k: dict(trucks=v[0], km=v[1]) for k, v in tour_km.items()}

# =========================================================================== #
# Fig 2  warm-up
# =========================================================================== #
w = pd.read_csv(f"{R}/warmup.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax[0].plot(w.day, w.lost.rolling(7, center=True, min_periods=1).mean(), color=BLUE, lw=1.8)
ax[0].axvline(20, color=INK2, ls="--", lw=1)
ax[0].text(21, ax[0].get_ylim()[1] * 0.92, "warm-up ends (day 20)", color=INK2, fontsize=8)
ax[0].set_title("Lost sales/day (7-day moving avg.)")
ax[0].set_xlabel("Simulated day"); ax[0].set_ylabel("Units")
ax[1].plot(w.day, w.dc_inv, color=BLUE, lw=1.8)
ax[1].axvline(20, color=INK2, ls="--", lw=1)
ax[1].set_title("DC on-hand inventory (mean of 200)")
ax[1].set_xlabel("Simulated day"); ax[1].set_ylabel("Units")
save(fig, "fig2_warmup.png")

# =========================================================================== #
# Fig 3  convergence
# =========================================================================== #
c = pd.read_csv(f"{R}/convergence.csv")
n = np.arange(1, len(c) + 1)
rm = c.fill_rate.expanding().mean().to_numpy()
rs = c.fill_rate.expanding().std().to_numpy()
hw = 1.96 * rs / np.sqrt(n)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax[0].plot(n[4:], 100 * rm[4:], color=BLUE, lw=1.8)
ax[0].fill_between(n[4:], 100 * (rm - hw)[4:], 100 * (rm + hw)[4:], color=BLUE, alpha=0.18, lw=0)
ax[0].set_title("Running mean fill rate with 95% CI"); ax[0].set_xlabel("Replications"); ax[0].set_ylabel("Fill rate (%)")
ax[1].plot(n[9:], 100 * hw[9:], color=BLUE, lw=1.8)
ax[1].axvline(300, color=INK2, ls="--", lw=1)
ax[1].text(310, ax[1].get_ylim()[1] * 0.85, f"N = 300 used\nhalf-width {100 * hw[299]:.3f} pp", color=INK2, fontsize=8)
ax[1].set_title("CI half-width (percentage points)"); ax[1].set_xlabel("Replications"); ax[1].set_ylabel("pp")
save(fig, "fig3_convergence.png")
tables["convergence"] = dict(hw300=float(100 * hw[299]), hw1000=float(100 * hw[-1]), mean=float(rm[-1]))

# =========================================================================== #
# Fig 4  fill-rate distribution per scenario (mean dot, p5-p95 range)
# =========================================================================== #
fig, ax = plt.subplots(figsize=(7.0, 4.0))
y = np.arange(len(order))[::-1]
stress = {"S9 Combined stress", "S10 Stress + mitigation", "S11 Stress, no mitigation, naive routing"}
for yy, s in zip(y, order):
    d = runs[runs.label == s].fill_rate * 100
    col = BLUE if s not in stress else ORANGE
    ax.plot([d.quantile(0.05), d.quantile(0.95)], [yy, yy], color=col, lw=3, solid_capstyle="round", alpha=0.45)
    ax.scatter(d.mean(), yy, s=40, color=col, zorder=3, edgecolor="white", linewidth=1)
    ax.text(d.quantile(0.05) - 0.4, yy, f"{d.mean():.1f}", ha="right", va="center", fontsize=7.5, color=INK)
ax.axvline(95, color=INK2, ls="--", lw=1)
ax.text(95.15, y[0] + 0.55, "95% target", color=INK2, fontsize=8, va="bottom")
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_xlabel("Fill rate (%)   |   dot = mean, bar = 5th-95th percentile of 300 runs")
ax.set_xlim(60, 101)
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="Single-factor scenarios"),
                   Line2D([], [], marker="o", color=ORANGE, ls="", label="Combined-stress family")],
          loc="upper left", fontsize=8)
save(fig, "fig4_fill_rate_by_scenario.png")

# =========================================================================== #
# Fig 5  cost breakdown (stacked bars)
# =========================================================================== #
groups = [
    ("Fleet ownership", ["c_fleet_own"], BLUE),
    ("Transport (km, dispatch, overtime, breakdowns)", ["c_distance", "c_route_fixed", "c_overtime", "c_breakdown"], ORANGE),
    ("Inventory holding", ["c_hold_store", "c_hold_dc"], AQUA),
    ("Lost sales", ["c_stockout"], YELLOW),
    ("Supplier ordering", ["c_ordering"], MAGENTA),
]
fig, ax = plt.subplots(figsize=(7.0, 4.2))
left = np.zeros(len(order))
for name, cols_, colr in groups:
    v = summ[cols_].sum(axis=1).to_numpy()
    ax.barh(y, v, left=left, color=colr, height=0.68, edgecolor="white", linewidth=1.5, label=name)
    left += v
for yy, tot in zip(y, left):
    ax.text(tot + 25, yy, f"{tot:,.0f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_xlabel("Average total cost per day (currency units)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=2, fontsize=7)
ax.set_xlim(0, left.max() * 1.1)
save(fig, "fig5_cost_breakdown.png")
tables["cost_groups"] = {SHORT[s]: {g[0]: float(summ.loc[i, g[1]].sum()) for g in groups} for i, s in enumerate(order)}

# =========================================================================== #
# Fig 6  cost vs service trade-off (full view + zoom on the crowded corner)
# =========================================================================== #
OFFS = {"S0": (-8, -12, "right"), "S1": (8, 0, "left"), "S2": (8, -3, "left"), "S3": (8, 0, "left"),
        "S4": (-8, -12, "right"), "S5": (0, -15, "center"), "S6": (8, 0, "left"), "S7": (-8, 6, "right"),
        "S8": (8, 0, "left"), "S9": (8, 0, "left"), "S10": (8, 0, "left"), "S11": (-8, -12, "right")}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
for k, ax in enumerate(axes):
    for i, s in enumerate(order):
        code = s.split(" ")[0]
        x, yv = summ.cost_day_mean[i], 100 * summ.fill_rate_mean[i]
        if k == 1 and not (1500 <= x <= 2150 and 93 <= yv <= 100.8):
            continue
        if k == 0 and code in ("S0", "S2", "S4", "S5", "S6", "S7", "S8", "S1"):
            ax.scatter(x, yv, s=18, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
            continue
        col = ORANGE if s in stress else BLUE
        ax.errorbar(x, yv, xerr=summ.cost_day_ci[i], yerr=100 * summ.fill_rate_ci[i], fmt="o", color=col, ms=6,
                    mec="white", mew=1, elinewidth=1.2, capsize=0, zorder=3)
        dx, dy, ha = OFFS[code]
        ax.annotate(code, (x, yv), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.5, color=INK)
    ax.set_xlabel("Average cost per day (currency units)")
axes[0].set_ylabel("Fill rate (%)")
axes[0].set_title("All scenarios")
axes[0].add_patch(Rectangle((1500, 93), 650, 7.8, fill=False, ec=INK2, ls="--", lw=1))
axes[0].text(1500, 91.6, "zoom", color=INK2, fontsize=8)
axes[1].set_xlim(1500, 2150); axes[1].set_ylim(93, 100.8)
axes[1].set_title("Zoom: cheap, high-service corner")
fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="Single-factor scenarios"),
                    Line2D([], [], marker="o", color=ORANGE, ls="", label="Combined-stress family")],
           loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.text(0.5, 1.0, "Error bars: 95% CI of the mean over 300 replications", ha="center", fontsize=8, color=INK2)
save(fig, "fig6_cost_vs_service.png")

# =========================================================================== #
# Fig 7  routing x traffic
# =========================================================================== #
rr = pd.read_csv(f"{R}/routing_runs.csv")
meths = ["naive", "nn", "opt"]
mlab = {"naive": "Naive", "nn": "Sweep + NN", "opt": "Sweep + NN + 2-opt"}
mets = [("km_day", "Distance driven (km/day)"), ("cost_day", "Total cost (per day)"),
        ("aborted_pct", "Stops not served (%)"), ("fill_rate", "Fill rate (%)")]
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
for ax, (m, t) in zip(axes.ravel(), mets):
    for k, (tr, col) in enumerate([("Normal traffic", BLUE), ("Congested traffic", ORANGE)]):
        vals = [rr[(rr.method == me) & (rr.traffic == tr)][m].mean() * (100 if m == "fill_rate" else 1) for me in meths]
        ci = [1.96 * rr[(rr.method == me) & (rr.traffic == tr)][m].std() / np.sqrt(300) * (100 if m == "fill_rate" else 1)
              for me in meths]
        ax.bar(np.arange(3) + (k - 0.5) * 0.38, vals, 0.34, color=col, label=tr, yerr=ci, error_kw=dict(lw=1, ecolor=INK2))
    ax.set_xticks(range(3)); ax.set_xticklabels(["Naive", "NN", "2-opt"])
    ax.set_title(t, fontsize=8)
    ax.grid(axis="x", visible=False)
    if m == "fill_rate":
        ax.set_ylim(95, 100)
fig.legend(handles=[Patch(color=BLUE, label="Normal traffic"), Patch(color=ORANGE, label="Congested traffic")],
           loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout()
save(fig, "fig7_routing_traffic.png")
tables["routing"] = {f"{a}|{b}": {m: float(rr[(rr.method == a) & (rr.traffic == b)][m].mean())
                                  for m in ["km_day", "cost_day", "aborted_pct", "fill_rate", "overtime_h_day", "on_time"]}
                     for a in meths for b in ["Normal traffic", "Congested traffic"]}

# =========================================================================== #
# Fig 8  fleet x safety-stock heat-maps (stress case)
# =========================================================================== #
g = pd.read_csv(f"{R}/grid_runs.csv")
gm = g.groupby(["fleet", "ss"])[["fill_rate", "on_time", "cost_day"]].mean().reset_index()
feas = gm[(gm.fill_rate >= 0.97) & (gm.on_time >= 0.90)].sort_values("cost_day")
best = feas.iloc[0]
cheapest_97 = gm[gm.fill_rate >= 0.97].sort_values("cost_day").iloc[0]
tables["grid_best"] = dict(fleet=float(best.fleet), ss=float(best.ss), fill=float(best.fill_rate),
                           on_time=float(best.on_time), cost=float(best.cost_day))
tables["grid_cheapest_fill97"] = dict(fleet=float(cheapest_97.fleet), ss=float(cheapest_97.ss),
                                      fill=float(cheapest_97.fill_rate), on_time=float(cheapest_97.on_time),
                                      cost=float(cheapest_97.cost_day))
fleets = sorted(gm.fleet.unique()); sss = sorted(gm.ss.unique())
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
for ax, (m, t, fmt, scale) in zip(axes, [("fill_rate", "Fill rate (%)", "{:.1f}", 100),
                                         ("on_time", "Next-day delivery (%)", "{:.0f}", 100),
                                         ("cost_day", "Cost per day", "{:,.0f}", 1)]):
    M = gm.pivot(index="fleet", columns="ss", values=m).loc[fleets, sss].to_numpy() * scale
    cmap = SEQ.reversed() if m == "cost_day" else SEQ
    im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = (M[i, j] - M.min()) / (M.max() - M.min() + 1e-9)
            dark = (v > 0.55) if m != "cost_day" else (v < 0.45)
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=6,
                    color="white" if dark else INK)
    bi, bj = fleets.index(best.fleet), sss.index(best.ss)
    ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.2))
    ax.set_xticks(range(len(sss))); ax.set_xticklabels([f"{s:g}" for s in sss])
    ax.set_yticks(range(len(fleets))); ax.set_yticklabels([f"{int(f)}" for f in fleets])
    ax.set_xlabel("Store safety stock (days)"); ax.set_title(t, fontsize=8)
    ax.grid(False)
axes[0].set_ylabel("Fleet size (trucks)")
fig.text(0.5, -0.17, "Darker = better in every panel (higher service, lower cost).\nOrange frame: cheapest setting with fill rate >= 97% and next-day delivery >= 90%.",
         ha="center", fontsize=6.5, color=INK2)
save(fig, "fig8_fleet_safety_stock_grid.png")
tables["grid"] = gm.round(4).to_dict(orient="records")

# =========================================================================== #
# Fig 9  tornado (one-at-a-time sensitivity)
# =========================================================================== #
t = pd.read_csv(f"{R}/tornado_runs.csv")
base = t[t.label == "base"][["fill_rate", "cost_day"]].mean()
rows = []
for lab, gdf in t[t.label != "base"].groupby(t.label.str.split("|").str[0]):
    d = {"param": lab}
    for tag in ["fav", "adv"]:
        sub = gdf[gdf.label.str.contains(f"\\|{tag}\\|")]
        d[tag + "_fill"] = 100 * (sub.fill_rate.mean() - base.fill_rate)
        d[tag + "_cost"] = sub.cost_day.mean() - base.cost_day
        d[tag + "_val"] = f"{float(sub.label.iloc[0].split('|')[2]):g}"
    rows.append(d)
tor = pd.DataFrame(rows)
tor["span_fill"] = tor.fav_fill.abs() + tor.adv_fill.abs()
tor = tor.sort_values("span_fill")
tables["tornado"] = tor.round(3).to_dict(orient="records")
fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2))
yy = np.arange(len(tor))
for ax, (k, ttl, unit) in zip(axes, [("fill", "Change in fill rate (percentage points)", ""),
                                    ("cost", "Change in cost per day", "")]):
    ax.barh(yy, tor["fav_" + k], color=BLUE, height=0.62, label="Setting that helps service")
    ax.barh(yy, tor["adv_" + k], color=ORANGE, height=0.62, label="Setting that hurts service")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(ttl, fontsize=9); ax.grid(axis="y", visible=False)
for ax in axes:
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{p}  [{a} / {b}]" for p, a, b in zip(tor.param, tor.fav_val, tor.adv_val)], fontsize=7)
axes[0].legend(fontsize=7, loc="lower left")
fig.subplots_adjust(hspace=0.3)
save(fig, "fig9_tornado.png")

# =========================================================================== #
# Fig 10  one trajectory per scenario (same random seed)
# =========================================================================== #
traj = json.load(open(f"{R}/trajectories.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
cols4 = {"S0 Baseline": BLUE, "S3 Supplier disruption": ORANGE, "S9 Combined stress": AQUA,
         "S10 Stress + mitigation": YELLOW}
for nm, d in traj.items():
    axes[0].plot(d["dc_inv"], color=cols4[nm], lw=1.6, label=SHORT[nm])
    axes[1].plot(d["backlog"], color=cols4[nm], lw=1.6)
axes[0].set_title("DC on-hand inventory (units)"); axes[1].set_title("Store orders waiting at DC (units)")
for a in axes: a.set_xlabel("Day (after warm-up)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.2))
save(fig, "fig10_trajectories.png")

# =========================================================================== #
# Fig 11  factorial main effects
# =========================================================================== #
e = pd.read_csv(f"{R}/factorial_effects.csv")
nice = {"A_fleet": "A  +1 truck (4 to 5)", "B_store_ss": "B  Store safety stock 0.5 to 1.5 d",
        "C_dc_replan": "C  Re-plan DC for real supplier lead time", "D_time_buffer": "D  Traffic buffer in route planning"}
fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.2))
for ax, (resp, ttl, sc) in zip(axes, [("fill_rate", "Effect on fill rate (pp)", 100), ("cost_day", "Effect on cost per day", 1)]):
    me = e[(e.response == resp) & (e.order == 1)].set_index("term").loc[list(nice)]
    yy = np.arange(len(me))[::-1]
    ax.barh(yy, me.effect * sc, color=BLUE, height=0.55)
    ax.errorbar(me.effect * sc, yy, xerr=1.96 * me.se * sc, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_title(ttl, fontsize=8); ax.grid(axis="y", visible=False)
for ax in axes:
    ax.set_yticks(yy); ax.set_yticklabels(list(nice.values()), fontsize=7.5)
fig.subplots_adjust(hspace=0.45)
save(fig, "fig11_factorial_effects.png")

# =========================================================================== #
# tables for the report
# =========================================================================== #
tables["summary"] = summ.round(5).to_dict(orient="records")
tables["paired"] = pd.read_csv(f"{R}/scenario_paired.csv").round(5).to_dict(orient="records")
tables["factorial"] = e.round(5).to_dict(orient="records")
tables["verification"] = json.load(open(f"{R}/verification.json"))
json.dump(tables, open(f"{R}/tables.json", "w"), indent=1)
print("figures:", sorted(os.listdir(F)))
print("best feasible grid cell:", tables["grid_best"])
print("cheapest >=97% fill:", tables["grid_cheapest_fill97"])
print("route demo:", tables["route_demo"])
print("convergence:", tables["convergence"])
