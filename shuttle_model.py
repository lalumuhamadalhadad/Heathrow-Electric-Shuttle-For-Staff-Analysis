"""
Heathrow staff-shuttle model, Steps B-D.

Step B  demand: solo drivers in bus-gap cells -> switchers -> riders -> trips -> fleet
Step C  carbon: car emissions avoided minus shuttle electricity (incl. empty running),
        location- and market-based electricity, on the full and the reporting boundary;
        break-even occupancy O* = k(1+r)eG/F_car
Step D  uncertainty:
        - one-at-a-time tornado (11 inputs)
        - bounding low/high cases (every input at its worse/better end)
        - Monte Carlo, 10,000 draws, triangular marginals, Gaussian copula for
          correlated inputs (independent run kept for comparison)
        - rank (Spearman) sensitivity from the independent Monte Carlo
        - service/policy scenarios S1, S2, S3, P, H30 (inputs.json "scenarios")
        - structural tests: gap rule, routing rule, rail cut-off and a rail-aware
          set for Ealing/Richmond
        - break-even occupancy contour and break-even switching rate
        - car-km and Slough-Windsor pilot checks
        - screening of vehicle and battery production + joint sensitivity (main run only)

All numbers come from inputs.json (value, label, source, range); nothing is hard-coded here.
Needs outputs/gap_cells/ from gap_exposure.py (run_all.py runs the steps in order).

Usage:
    python shuttle_model.py              -> outputs/main/      (all results in the report)
    python shuttle_model.py --marginal   -> outputs/marginal/  (marginal electricity-factor test)
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent
MARGINAL = "--marginal" in sys.argv     # location grid factor x1.25 (inputs.json "marginal_test")
OUT = HERE / "outputs" / ("marginal" if MARGINAL else "main")
OUT.mkdir(parents=True, exist_ok=True)

IN = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
if MARGINAL:
    IN.update(IN["marginal_test"]["overrides"])
V = {k: v["value"] for k, v in IN.items() if isinstance(v, dict) and "value" in v}
N_MC = 10_000
SEED = 771

# ---------------------------------------------------------------- geometry
def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))

HLAT, HLON = V["heathrow_point"]
CORR = V["corridors"]
STRAIGHT = {c: km(d["lat"], d["lon"], HLAT, HLON) for c, d in CORR.items()}

# ---------------------------------------------------------------- Step A gap cells
TT = pd.read_csv((HERE / V["gap_cells_file"]).resolve())

def gap_hours(metric, threshold, rail_cut=None):
    """Gap hours per area. A cell is a gap if there is no connection or metric > threshold.
    rail_cut: for bus-only areas keep only hours before this time (rail-aware set)."""
    out = {}
    for c in CORR:
        sub = TT[TT.origin == c]
        hrs = [r.arrive_by for r in sub.itertuples()
               if (r.status == "no connection") or (pd.notna(getattr(r, metric)) and getattr(r, metric) > threshold)]
        if rail_cut and CORR[c]["set"] == "bus_only":
            hrs = [h for h in hrs if h < rail_cut]
        out[c] = sorted(hrs)
    return out

BASE_RULE = V["gap_rule"]
GAP_V1 = gap_hours(BASE_RULE["metric"], BASE_RULE["threshold_min"])
GAP_V1_RAIL = gap_hours(BASE_RULE["metric"], BASE_RULE["threshold_min"], V["rail_first_arrival"])
# check that the rule reproduces the Step A status column
assert GAP_V1 == {c: sorted(TT.loc[(TT.origin == c) & (TT.status != "OK"), "arrive_by"]) for c in CORR}, "gap rule mismatch"

# weighted gap exposure g[c][h] in (0, 1] from the final routing run (gap_exposure.py)
GX = pd.read_csv((HERE / V["gap_exposure_file"]).resolve())
def gap_weights(rule, rail_cut=None):
    out = {}
    for c in CORR:
        sub = GX[(GX.area == c) & (GX[rule] > 0)]
        w = {r.shift_time: float(r[rule]) for _, r in sub.iterrows()}
        if rail_cut and CORR[c]["set"] == "bus_only":
            w = {h: x for h, x in w.items() if h < rail_cut}
        out[c] = dict(sorted(w.items()))
    return out
def hw(m):
    """(hour, weight) pairs for a gap-hour list (weight 1) or a weighted dict."""
    return m.items() if isinstance(m, dict) else [(h, 1.0) for h in m]
RULE = V["gap_exposure_rule"]
GAP = gap_weights(RULE)
GAP_RAIL = gap_weights(RULE, V["rail_first_arrival"])

WEST = [c for c, d in CORR.items() if d["set"] == "core"]
BUSONLY = [c for c, d in CORR.items() if d["set"] == "bus_only"]
UPPER = [c for c, d in CORR.items() if d["set"] == "upper_bound"]
STEP_A_AREAS = [c for c, d in CORR.items() if d["set"] != "upper_bound"]   # areas routed in Step A
HOURS = list(V["arrival_share"])
GAP_UB = {c: HOURS for c in UPPER} if V["upper_bound_rule"] == "all_hours" else {c: [] for c in UPPER}
SETS = {  # name -> (corridors, gap-hour map)
    "west": (WEST, GAP),
    "west+rail-aware": (WEST + BUSONLY, GAP_RAIL),
    "west+bus-only": (WEST + BUSONLY, GAP),
    "west+upper-bound": (WEST + UPPER, {**GAP, **GAP_UB}),
    "west+rail-aware+upper-bound": (WEST + BUSONLY + UPPER, {**GAP_RAIL, **GAP_UB}),
}

# ---------------------------------------------------------------- model (vectorised)
RANGED = ["staff_total", "solo_share", "road_detour", "shifts_per_week", "switch_rate",
          "bus_abstraction", "car_factor", "shuttle_energy", "routing_factor",
          "empty_running", "elec_location"]

def model(p, corridors, gmap, basis="location"):
    """Annual results per corridor. Values in p may be scalars or numpy arrays (MC draws)."""
    G = p["elec_location"] if basis == "location" else p["elec_market"]
    Fc = p["car_factor"]
    if p.get("boundary") == "reporting":      # Heathrow reporting boundary (no WTT, no T&D)
        Fc = Fc * V["car_factor_ttw"] / V["car_factor"]
        G = G * V["elec_location_gen"] / V["elec_location"] if basis == "location" else V["elec_market_gen"]
    D = p["working_weeks"] * p["shifts_per_week"]           # commuting days per colleague per year
    cap = p["shuttle_capacity"] * p["design_load_factor"]
    res = {}
    for c in corridors:
        d = STRAIGHT[c] * p["road_detour"]                   # one-way car road km
        o = CORR[c]["share"]
        solo_gap, trips_day = 0.0, 0.0
        for h, wgt in hw(gmap[c]):
            g_h = p["staff_total"] * o * p["arrival_share"][h] * p["solo_share"] * wgt   # eq. (1)
            solo_gap = solo_gap + g_h
            riders_day = g_h * p["switch_rate"] / (1 - p["bus_abstraction"]) * D / p["service_days"]
            trips_day = trips_day + 2 * np.ceil(riders_day / cap)                     # in + out, eq. (3)
        if p.get("fixed_trips") is not None:                 # timetable fixed (break-even test ii)
            trips_day = p["fixed_trips"][c]
        R = p["switch_rate"] * solo_gap                                             # eq. (2)
        P = R / (1 - p["bus_abstraction"])
        car_t = R * 2 * D * d * Fc / 1000                              # eq. (4)
        loaded_yr = trips_day * p["service_days"]
        sh_vkm = loaded_yr * p["routing_factor"] * d * (1 + p["empty_running"])
        sh_t = sh_vkm * p["shuttle_energy"] * G / 1000                              # eq. (5)
        with np.errstate(divide="ignore", invalid="ignore"):
            occ = np.where(loaded_yr > 0, P * 2 * D / np.where(loaded_yr > 0, loaded_yr, 1), np.nan)
        res[c] = dict(solo_gap=solo_gap, R=R, P=P, trips_day=trips_day, occ=occ, car_vkm=R * 2 * D * d,
                      sh_vkm=sh_vkm, MWh=sh_vkm * p["shuttle_energy"] / 1000, car_t=car_t, sh_t=sh_t,
                      net_t=car_t - sh_t, road_km=d)
    return res

def net(p, corridors, gmap, basis="location"):
    r = model(p, corridors, gmap, basis)
    return sum(v["net_t"] for v in r.values())

def fleet(p, corridors, gmap):
    """Peak vehicles in service in any clock hour: inbound before the shift, outbound after it."""
    D = p["working_weeks"] * p["shifts_per_week"]
    cap = p["shuttle_capacity"] * p["design_load_factor"]
    by_hour = {}
    for c in corridors:
        d = STRAIGHT[c] * p["road_detour"]
        rt_min = 2 * p["routing_factor"] * d / p["avg_speed_kmh"] * 60 + 2 * p["layover_min"]
        for h, wgt in hw(gmap[c]):
            riders_day = (wgt * p["staff_total"] * CORR[c]["share"] * p["arrival_share"][h] * p["solo_share"]
                          * p["switch_rate"] / (1 - p["bus_abstraction"]) * D / p["service_days"])
            n = math.ceil(riders_day / cap)
            veh = math.ceil(n * rt_min / 60)
            h_in = int(h[:2]); h_out = (h_in + int(p["shift_length_h"])) % 24
            for hh in (h_in, h_out):
                by_hour[hh] = by_hour.get(hh, 0) + veh
    return max(by_hour.values()) if by_hour else 0

def breakeven(p, G):
    return p["routing_factor"] * (1 + p["empty_running"]) * p["shuttle_energy"] * G / p["car_factor"]

# ---------------------------------------------------------------- scenario inputs
def scenario_inputs(key):
    """Returns (central parameter dict, ranges dict {param: (low, mode, high)}) for a scenario."""
    p = dict(V)
    rng_ = {k: (IN[k]["low"], IN[k]["value"], IN[k]["high"]) for k in RANGED}
    for k, ov in V["scenarios"][key]["overrides"].items():
        if isinstance(ov, dict):
            p[k] = ov["value"]; rng_[k] = (ov["low"], ov["value"], ov["high"])
        else:
            p[k] = ov
            rng_.pop(k, None)
    return p, rng_

SCEN = list(V["scenarios"])
BASE, BASE_RNG = scenario_inputs("S1")

# ---------------------------------------------------------------- Monte Carlo machinery
def tri_ppf(u, a, c, b):
    """Inverse CDF of a triangular(a, mode c, b); mode may equal a or b."""
    if b <= a:
        return np.full_like(u, a, dtype=float)
    fc = (c - a) / (b - a)
    return np.where(u < fc, a + np.sqrt(u * (b - a) * (c - a)), b - np.sqrt((1 - u) * (b - a) * (b - c)))

def draw(ranges, correlated, seed=SEED):
    keys = list(ranges)
    rng = np.random.default_rng(seed)
    C = np.eye(len(keys))
    if correlated:
        for e in V["correlations"]:
            if e["a"] in keys and e["b"] in keys:
                i, j = keys.index(e["a"]), keys.index(e["b"])
                C[i, j] = C[j, i] = 2 * math.sin(math.pi * e["rho"] / 6)   # Spearman -> Pearson (normal)
    Z = rng.standard_normal((N_MC, len(keys))) @ np.linalg.cholesky(C).T
    U = norm.cdf(Z)
    return {k: tri_ppf(U[:, i], *ranges[k]) for i, k in enumerate(keys)}

BENCH = V["benchmarks"]
def mc_stats(v, central, v_rep=None):
    v = np.asarray(v)
    vr = np.asarray(v if v_rep is None else v_rep)
    extra = {f"rep_{q}": f(vr) for q, f in [("p05", lambda x: np.percentile(x, 5)), ("median", np.median),
                                             ("p95", lambda x: np.percentile(x, 95))]}
    for b, val in BENCH.items():
        extra[f"pct_{b}"] = 100 * np.median(vr) / val
    return dict(p05=np.percentile(v, 5), median=np.median(v), mean=v.mean(), p95=np.percentile(v, 95),
                central=central, central_percentile=100 * np.mean(v <= central),
                prob_negative=float(np.mean(v < 0)), n_negative=int(np.sum(v < 0)), n_negative_reporting=int(np.sum(vr < 0)),
                share_cut_p05=100 * np.percentile(vr, 5) / V["staff_cut_needed_2030"],
                share_cut_median=100 * np.median(vr) / V["staff_cut_needed_2030"],
                share_cut_p95=100 * np.percentile(vr, 95) / V["staff_cut_needed_2030"], **extra)

# ================================================================ Step B + C (central, S1)
rows_sum, per_corr = [], []
for sname, (cs, gm) in SETS.items():
    for basis in ["location", "market"]:
        r = model(BASE, cs, gm, basis)
        df = pd.DataFrame([dict(corridor=c, gap_hours=",".join(gm[c]), road_km=v["road_km"],
                                solo_drivers_in_gap=v["solo_gap"], switching_drivers=v["R"], shuttle_riders=v["P"],
                                loaded_trips_per_day=v["trips_day"], mean_occupancy=float(v["occ"]),
                                car_vkm_avoided=v["car_vkm"], shuttle_vkm=v["sh_vkm"], shuttle_MWh=v["MWh"],
                                car_t_avoided=v["car_t"], shuttle_t=v["sh_t"], net_t=v["net_t"]) for c, v in r.items()])
        df.insert(0, "electricity_basis", basis); df.insert(0, "corridor_set", sname)
        per_corr.append(df)
        fl = fleet(BASE, cs, gm)
        rows_sum.append(dict(corridor_set=sname, basis=basis, solo_in_gap=df.solo_drivers_in_gap.sum(),
                             switching=df.switching_drivers.sum(), riders=df.shuttle_riders.sum(),
                             loaded_trips_day=df.loaded_trips_per_day.sum(), peak_fleet=fl,
                             car_t=df.car_t_avoided.sum(), shuttle_t=df.shuttle_t.sum(), net_t=df.net_t.sum(),
                             net_t_reporting=net({**BASE, "boundary": "reporting"}, cs, gm, basis),
                             share_of_staff_cut_pct=100 * net({**BASE, "boundary": "reporting"}, cs, gm, basis) / V["staff_cut_needed_2030"],
                             share_of_colleague_inventory_pct=100 * df.net_t.sum() / V["colleague_inventory_2025"],
                             mean_occupancy=(df.mean_occupancy * df.loaded_trips_per_day).sum() / df.loaded_trips_per_day.sum(),
                             t_per_vehicle=df.net_t.sum() / max(fl, 1)))
PC = pd.concat(per_corr)
PC.round(3).to_csv(OUT / "results_by_corridor.csv", index=False)
S = pd.DataFrame(rows_sum)
S.round(2).to_csv(OUT / "summary.csv", index=False)
O_loc, O_mkt = breakeven(BASE, V["elec_location"]), breakeven(BASE, V["elec_market"])
c0 = S.query("corridor_set=='west' and basis=='location'").net_t.item()

# plausibility (not calibration): all solo drivers in the five gap areas, all hours
plaus = sum(V["staff_total"] * d["share"] * V["solo_share"] * 2 * V["working_weeks"] * V["shifts_per_week"]
            * STRAIGHT[c] * V["road_detour"] * V["car_factor"] / 1000 for c, d in CORR.items() if d["set"] in ("core", "bus_only"))
plaus_share = sum(d["share"] for d in CORR.values() if d["set"] in ("core", "bus_only"))

# ================================================================ Step D1: tornado (west, location)
torn = []
for k in RANGED:
    lo, hi = IN[k]["low"], IN[k]["high"]
    r_lo = net({**BASE, k: lo}, WEST, GAP); r_hi = net({**BASE, k: hi}, WEST, GAP)
    torn.append(dict(param=k, low_value=lo, high_value=hi, net_at_low=r_lo, net_at_high=r_hi, swing=abs(r_hi - r_lo)))
T = pd.DataFrame(torn).sort_values("swing", ascending=False)
T.round(2).to_csv(OUT / "tornado_west_location.csv", index=False)

# D2: bounding cases (all inputs at worse / better end)
worse = {r.param: (r.low_value if r.net_at_low < r.net_at_high else r.high_value) for r in T.itertuples()}
better = {r.param: (r.high_value if r.net_at_low < r.net_at_high else r.low_value) for r in T.itertuples()}
bnd = []
for name, upd in [("low (all worse)", worse), ("central", {}), ("high (all better)", better)]:
    for sname, (cs, gm) in SETS.items():
        p = {**BASE, **upd}
        bnd.append(dict(case=name, corridor_set=sname, net_t_location=net(p, cs, gm, "location"),
                        net_t_market=net(p, cs, gm, "market")))
B = pd.DataFrame(bnd)
B.round(1).to_csv(OUT / "bounding_cases.csv", index=False)

# D3: Monte Carlo for every scenario x corridor set x basis, correlated (main) and independent (check)
mc_rows, MC_VALUES = [], {}
for key in SCEN:
    pc, rg = scenario_inputs(key)
    for corr in (True, False):
        dr = draw(rg, corr)
        p = {**pc, **dr}
        for sname, (cs, gm) in SETS.items():
            for basis in ["location", "market"]:
                v = net(p, cs, gm, basis)
                central = net(pc, cs, gm, basis)
                v_rep = net({**p, "boundary": "reporting"}, cs, gm, basis)
                MC_VALUES[(key, corr, sname, basis)] = v
                mc_rows.append(dict(scenario=key, scenario_name=V["scenarios"][key]["name"],
                                    correlated=corr, corridor_set=sname, basis=basis, **mc_stats(v, central, v_rep)))
        if key == "S1" and not corr:
            DRAWS_IND = dr
MC = pd.DataFrame(mc_rows)
MC.round(3).to_csv(OUT / "montecarlo.csv", index=False)
MCm = MC[MC.correlated]

# D4: rank sensitivity (independent draws, S1, west, location)
y = MC_VALUES[("S1", False, "west", "location")]
RS = pd.DataFrame([dict(param=k, spearman_rho=spearmanr(DRAWS_IND[k], y)[0]) for k in RANGED])
RS["abs"] = RS.spearman_rho.abs()
RS = RS.sort_values("abs", ascending=False).drop(columns="abs")
RS.round(3).to_csv(OUT / "rank_sensitivity_west_location.csv", index=False)

# D5: structural test - gap rule
gr = []
for t in [dict(name="Base: trip > 60 min", metric=BASE_RULE["metric"], threshold_min=BASE_RULE["threshold_min"])] + IN["gap_rule"]["tests"]:
    gm = gap_hours(t["metric"], t["threshold_min"])
    for scope, cs in [("west", WEST), ("all seven areas", STEP_A_AREAS)]:
        r = model(BASE, cs, gm, "location")
        gr.append(dict(rule=t["name"], scope=scope, gap_cells=sum(len(gm[c]) for c in cs),
                       areas_with_gap=",".join(c for c in cs if gm[c]),
                       solo_in_gap=sum(v["solo_gap"] for v in r.values()),
                       net_t_location=sum(v["net_t"] for v in r.values()),
                       net_t_market=net(BASE, cs, gm, "market")))
GR = pd.DataFrame(gr)
GR.round(1).to_csv(OUT / "gap_rule_test.csv", index=False)

# ================================================================ uptake, access and structural tests
pc_s1, rng_s1 = scenario_inputs("S1")
# break-even uptake: net saving vs switching rate (central inputs, bus abstraction fixed at central)
up = []
for a in V["uptake_grid"]:
    for sname in ["west", "west+rail-aware"]:
        cs, gm = SETS[sname]
        for basis in ["location", "market"]:
            r = model({**BASE, "switch_rate": a}, cs, gm, basis)
            up.append(dict(corridor_set=sname, basis=basis, switch_rate=a, net_t=sum(v["net_t"] for v in r.values()),
                           **{f"net_{c}": r[c]["net_t"] for c in cs if c in WEST}))
UP = pd.DataFrame(up); UP.round(2).to_csv(OUT / "uptake_breakeven.csv", index=False)
fine = np.round(np.arange(0.001, 0.501, 0.001), 3)
def a_star(cs, gm, basis, corridor=None):
    for a in fine:
        r = model({**BASE, "switch_rate": a}, cs, gm, basis)
        v = r[corridor]["net_t"] if corridor else sum(x["net_t"] for x in r.values())
        if v > 0:
            return a
    return np.nan
def a_star_fixed(cs, gm, basis, corridor=None):
    """Timetable fixed at the central number of trips: net = a*K - E_sh, so a* = E_sh / K."""
    r0 = model(BASE, cs, gm, basis)
    ft = {c: r0[c]["trips_day"] for c in cs}
    keys = [corridor] if corridor else cs
    sh = sum(r0[c]["sh_t"] for c in keys); K = sum(r0[c]["car_t"] for c in keys) / BASE["switch_rate"]
    return round(sh / K, 4) if K > 0 else np.nan
ASTAR = pd.DataFrame([dict(scope=c or sname, basis=b, breakeven_switch_rate=a_star(*SETS[sname], b, c),
                           breakeven_fixed_timetable=a_star_fixed(*SETS[sname], b, c))
                      for sname, c in [("west", None), ("west", "Windsor"), ("west", "Staines"), ("west", "Slough"),
                                       ("west+rail-aware", None)] if (c is None or c in SETS[sname][0])
                      for b in ["location", "market"]])
ASTAR.to_csv(OUT / "uptake_breakeven_rates.csv", index=False)

# access metric: colleagues (all modes) whose shift hour has no <=60 min bus, and per average day
acc = []
for sname in ["west", "west+rail-aware", "west+bus-only"]:
    cs, gm = SETS[sname]
    D = V["working_weeks"] * V["shifts_per_week"]
    for c in cs:
        cells = sum(w * V["staff_total"] * CORR[c]["share"] * V["arrival_share"][h] for h, w in hw(gm[c]))
        acc.append(dict(corridor_set=sname, corridor=c, gap_hours=len(gm[c]), colleagues_in_gap=cells,
                        colleagues_per_day=cells * D / 365, solo_drivers_in_gap=cells * V["solo_share"],
                        non_drivers_in_gap=cells * (1 - V["solo_share"])))
ACC = pd.DataFrame(acc); ACC.round(1).to_csv(OUT / "access_metric.csv", index=False)

# rail cut-off test
rc = []
for cut in V["rail_cut_tests"]:
    gm = gap_weights(RULE, cut)
    for basis in ["location", "market"]:
        rc.append(dict(rail_first_arrival=cut, basis=basis, gap_cells=sum(len(gm[c]) for c in WEST + BUSONLY),
                       net_t=net(BASE, WEST + BUSONLY, gm, basis)))
RC = pd.DataFrame(rc); RC.round(1).to_csv(OUT / "rail_cut_test.csv", index=False)

# factor-year check (DESNZ 2024 vs 2025) and boundary check, central S1 west
fy = []
for lab, upd in [("DESNZ 2025 (V2)", {}), ("DESNZ 2024 (v2.1)", V["desnz2024_check"])]:
    for bnd in ["full", "reporting"]:
        for basis in ["location", "market"]:
            fy.append(dict(factor_set=lab, boundary=bnd, basis=basis,
                           net_t_west=net({**BASE, **upd, "boundary": bnd}, WEST, GAP, basis)))
FY = pd.DataFrame(fy); FY.round(1).to_csv(OUT / "factor_year_boundary_check.csv", index=False)

# routing-rule test: how the west and rail-aware results depend on the routing rule
rr = []
for rule in ["v1", "v2rule", "cbs", "base", "best", "weekend", "base45", "base75"]:
    for sname, cut in [("west", None), ("west+rail-aware", V["rail_first_arrival"])]:
        gm = gap_weights(rule, cut); cs = SETS[sname][0]
        r = model(BASE, cs, gm, "location")
        prc = {**pc_s1, **draw(rng_s1, True)}
        mc = net(prc, cs, gm, "location")
        rr.append(dict(rule=rule, corridor_set=sname, solo_in_gap=sum(v["solo_gap"] for v in r.values()),
                       trips_day=sum(v["trips_day"] for v in r.values()), fleet=fleet(BASE, cs, gm),
                       net_central=sum(v["net_t"] for v in r.values()), mc_median=np.median(mc),
                       mc_p05=np.percentile(mc, 5), mc_p95=np.percentile(mc, 95),
                       mc_median_reporting=np.median(net({**prc, "boundary": "reporting"}, cs, gm, "location")),
                       **{f"net_{c}": r[c]["net_t"] for c in cs}))
RR = pd.DataFrame(rr); RR.round(1).to_csv(OUT / "routing_rule_test.csv", index=False)
plaus_ttw = plaus * V["car_factor_ttw"] / V["car_factor"]

# ================================================================ printout
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
log = []
P_ = lambda *a: log.append(" ".join(str(x) for x in a))
P_("Straight-line km:", {c: round(v, 1) for c, v in STRAIGHT.items()})
P_("Gap hours (base rule):", {c: h for c, h in GAP.items() if h})
P_("Gap hours (rail-aware):", {c: GAP_RAIL[c] for c in WEST + BUSONLY})
P_("Upper-bound areas (all hours, not routed):", {c: round(STRAIGHT[c], 1) for c in UPPER})
P_("\nSUMMARY (central, S1)\n", S.round(1).to_string(index=False))
P_(f"\nBreak-even occupancy O*: location {O_loc:.2f}, market {O_mkt:.3f}; "
   f"S2 {breakeven(scenario_inputs('S2')[0], V['elec_location']):.2f}; S3 {breakeven(scenario_inputs('S3')[0], V['elec_location']):.2f}; "
   f"H30 {breakeven(scenario_inputs('H30')[0], scenario_inputs('H30')[0]['elec_location']):.2f}")
P_(f"Plausibility: solo-driver car emissions, five gap areas ({100*plaus_share:.0f}% of staff), all hours = {plaus:,.0f} t "
   f"= {100*plaus/V['colleague_inventory_2025']:.1f}% of {V['colleague_inventory_2025']:,} t - not a calibration")
P_(f"Plausibility on reporting boundary (TTW): {plaus_ttw:,.0f} t = {100*plaus_ttw/V['colleague_inventory_2025']:.1f}% of {V['colleague_inventory_2025']:,} t")
P_("\nBREAK-EVEN UPTAKE\n", ASTAR.to_string(index=False))
P_("\nUPTAKE CURVE (west, location)\n", UP.query("corridor_set=='west' and basis=='location'").round(1).to_string(index=False))
P_("\nACCESS METRIC\n", ACC.round(0).to_string(index=False))
P_("\nRAIL CUT-OFF TEST\n", RC.round(1).to_string(index=False))
P_("\nROUTING RULE TEST (S1, location)\n", RR.round(1).to_string(index=False))
P_("\nFACTOR YEAR / BOUNDARY CHECK\n", FY.round(1).to_string(index=False))
P_("\nTORNADO (west, location)\n", T.round(1).to_string(index=False))
P_("\nRANK SENSITIVITY (Spearman, independent MC, west, location)\n", RS.round(2).to_string(index=False))
P_("\nBOUNDING CASES\n", B.round(1).to_string(index=False))
cols = ["scenario", "correlated", "corridor_set", "basis", "p05", "median", "p95", "central", "central_percentile", "prob_negative", "rep_median", "share_cut_median", "pct_passenger_80pct_of_trend", "pct_staff_own_49pct_cut"]
P_("\nMONTE CARLO\n", MC[cols].round(2).to_string(index=False))
P_("\nGAP RULE TEST (S1 central)\n", GR.round(1).to_string(index=False))
txt = "\n".join(log)
(OUT / "run_log.txt").write_text(txt, encoding="utf-8")
print(txt)

# ================================================================ car-km, pilot and negative-draw checks
# (1) same timetable, 100% vs 50% of switchers' car-km removed; (2) Slough-Windsor pilot; (3) negative MC draws
cs, gm = SETS["west"]
a0 = BASE["switch_rate"]
rows = []
for label, extra, basis in [("full, location", {}, "location"), ("reporting, location", {"boundary": "reporting"}, "location"),
                            ("full, market", {}, "market")]:
    r = model({**BASE, **extra}, cs, gm, basis)
    for scope, keys in [("west", cs), ("Slough+Windsor", ["Slough", "Windsor"])]:
        car = sum(r[c]["car_t"] for c in keys); sh = sum(r[c]["sh_t"] for c in keys)
        trips = sum(r[c]["trips_day"] for c in keys)
        for f in (1.0, 0.5):
            rows.append(dict(scope=scope, basis=label, car_km_removed=f, trips_day=trips, car_t=round(f * car, 1),
                             shuttle_t=round(sh, 1), net_t=round(f * car - sh, 1),
                             breakeven_fixed_timetable=round(a0 * sh / (f * car), 4)))
T = pd.DataFrame(rows); T.to_csv(OUT / "v4_1_carkm_and_pilot.csv", index=False); print(T.to_string())
# Slough-Windsor pilot with trips that follow demand (its own timetable)
pc = ["Slough", "Windsor"]
gm_p = {c: gm[c] for c in pc}
pilot = dict(fleet=fleet(BASE, pc, gm_p))
for basis in ["location", "market"]:
    pilot[f"breakeven_follow_{basis}"] = a_star(pc, gm_p, basis)
    pilot[f"breakeven_fixed_{basis}"] = a_star_fixed(pc, gm_p, basis)
    # trips follow demand but only half of car-km removed
    for a in np.round(np.arange(0.001, 0.501, 0.001), 3):
        r = model({**BASE, "switch_rate": a}, pc, gm_p, basis)
        if sum(0.5 * r[c]["car_t"] - r[c]["sh_t"] for c in pc) > 0:
            pilot[f"breakeven_follow_half_carkm_{basis}"] = a; break
for a in np.round(np.arange(0.001, 0.501, 0.001), 3):
    r = model({**BASE, "switch_rate": a}, cs, gm, "location")
    if sum(0.5 * r[c]["car_t"] - r[c]["sh_t"] for c in cs) > 0:
        pilot["west_breakeven_follow_half_carkm_location"] = a; break
pilot["west_fleet"] = fleet(BASE, cs, gm)
MCx = MC
cols = [c for c in ["scenario", "correlated", "corridor_set", "basis", "median", "n_negative", "n_negative_reporting"] if c in MCx.columns]
MCx[cols].to_csv(OUT / "v4_1_mc_negative_draws.csv", index=False)
print(MCx[(MCx.scenario == "S1")][cols].to_string())
pd.Series(pilot).to_csv(OUT / "v4_1_pilot_breakeven.csv", header=["value"]); print(pd.Series(pilot))

# ================================================================ vehicle and battery production (screening)
# Outside the Category 7 boundary, so reported beside the net saving, not inside it.
# Inputs: inputs.json "production_check" (Huber et al. 2022, Table 3 and Sec. 2.3).
#   per vehicle (t) = sum(g/pkm of production stages) x occupancy x lifetime km / 1e6
#   per vkm (g)     = per vehicle / lifetime km  (case A: Huber lifetime; case B: 2 x lifetime, one battery replacement)
#   annual (t)      = per vkm x western shuttle vkm / 1e6
# Huber's battery per kWh of capacity is compared with the review range of Aichberger & Jungmeier 2020.
if not MARGINAL:
    E = IN["production_check"]
    g = {k: v for k, v in E["huber_g_per_pkm"].items() if k not in E["exclude"]}
    life_km = E["huber_annual_km"] * E["huber_life_years"]
    occ = E["huber_occupancy"]
    veh_t = sum(g.values()) * occ * life_km / 1e6
    bat_t = g["battery_production"] * occ * life_km / 1e6
    k = E["longer_life_factor"]
    per_vkm = {"A: Huber lifetime": veh_t * 1e6 / life_km,
               "B: double lifetime, one battery replacement": (veh_t + (k - 1) * bat_t) * 1e6 / (k * life_km)}

    R = pd.read_csv(OUT / "results_by_corridor.csv")
    S = pd.read_csv(OUT / "summary.csv")
    w = R[(R.corridor_set == "west") & (R.electricity_basis == "location")]
    vkm = w.shuttle_vkm.sum()
    s = S[(S.corridor_set == "west") & (S.basis == "location")].iloc[0]
    rows = []
    for case, gv in per_vkm.items():
        prod_t = gv * vkm / 1e6
        rows.append(dict(case=case, vehicle_t=round(veh_t, 2), battery_t=round(bat_t, 2), lifetime_km=life_km * (k if case.startswith("B") else 1),
                         g_per_vkm=round(gv, 1), west_shuttle_vkm=round(vkm), fleet=int(s.peak_fleet),
                         km_per_vehicle_year=round(vkm / s.peak_fleet), production_t_per_year=round(prod_t, 1),
                         shuttle_electricity_t=round(s.shuttle_t, 1), net_t_central=round(s.net_t, 1),
                         net_minus_production_t=round(s.net_t - prod_t, 1), share_of_net_pct=round(100 * prod_t / s.net_t, 1)))
    car_t = w.car_t_avoided.sum()
    for r in rows:
        r["car_t_avoided"] = round(car_t, 1)
        r["electricity_plus_production_share_of_car_pct"] = round(100 * (s.shuttle_t + r["production_t_per_year"]) / car_t, 1)
        r["huber_battery_kgCO2e_per_kWh"] = round(bat_t * 1000 / E["huber_battery_kWh"])
        r["review_median_q25_q75"] = "{median}/{q25}/{q75}".format(**E["review_battery_kgCO2e_per_kWh"])
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "production_check.csv", index=False)
    print(T.T.to_string())

    # ---------------------------------------------------------------- joint sensitivity
    # Fixed central timetable (56 loaded trips/day): shuttle emissions do not change with the share of
    # car-km removed. net = q x car_t - shuttle_t(electricity factor) - production.
    mg = IN["marginal_test"]["overrides"]["elec_location"]["value"]
    sh_marg = round(sum(v["sh_t"] for v in model({**BASE, "elec_location": mg}, WEST, GAP, "location").values()), 2)
    J = []
    for q in (1.0, 0.5):
        for elec, sh in (("average (DESNZ 2025)", s.shuttle_t), ("marginal (x1.25)", sh_marg)):
            for prod, B in [("none", 0.0)] + [(r["case"], r["production_t_per_year"]) for r in rows]:
                J.append(dict(car_km_removed=q, electricity=elec, production=prod, car_t=round(q * car_t, 1),
                              shuttle_electricity_t=round(sh, 1), production_t=B, net_t=round(q * car_t - sh - B, 1)))
    JS = pd.DataFrame(J)
    JS.to_csv(OUT / "joint_sensitivity.csv", index=False)
    print(JS.to_string())
