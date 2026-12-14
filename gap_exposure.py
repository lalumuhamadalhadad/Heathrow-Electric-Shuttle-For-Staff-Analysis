from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "gap_cells"; OUT.mkdir(parents=True, exist_ok=True)
R = pd.read_csv(HERE / "data" / "routing" / "to_work.csv")
R = R.rename(columns={"from_id": "point", "to_id": "terminal"})
AREA = {"Hounslow": "Hounslow", "Feltham": "Hounslow", "Cranford": "Hounslow", "Hillingdon": "Hillingdon", "Hayes": "Hillingdon",
        "West Drayton": "Hillingdon", "Ealing": "Ealing", "Southall": "Ealing", "Acton": "Ealing", "Slough": "Slough",
        "Langley": "Slough", "Cippenham": "Slough", "Britwell": "Slough", "Richmond": "Richmond", "Twickenham": "Richmond",
        "Teddington": "Richmond", "Windsor": "Windsor", "Dedworth": "Windsor", "Old Windsor": "Windsor", "Datchet": "Windsor",
        "Staines": "Staines", "Ashford": "Staines", "Stanwell": "Staines", "Egham Hythe": "Staines"}
R["area"] = R.point.map(AREA)
R = R[R.point != "Windsor"]
R["feasible"] = R.travel_time.notna() & (R.travel_time <= R.minutes_before)
F = R[R.feasible]
key = ["date", "shift_time", "point", "area", "terminal"]
cells = R[key].drop_duplicates()
best_any = F.groupby(key).travel_time.min().rename("min_trip")                     # rule A
latest = F.sort_values("minutes_before").groupby(key).first()[["travel_time", "minutes_before"]] \
    .rename(columns={"travel_time": "latest_trip", "minutes_before": "latest_b"})   # rule B
C = cells.merge(best_any, on=key, how="left").merge(latest, on=key, how="left")
C.to_csv(OUT / "cells.csv", index=False)
WD, WE = ["Tue 27 Oct 2026", "Thu 29 Oct 2026"], ["Sat 31 Oct 2026", "Sun 1 Nov 2026"]
def g(df, col="min_trip", th=60):
    x = df.assign(gap=df[col].isna() | (df[col] > th))
    return x.groupby(["area", "shift_time"]).gap.mean()
wd = C[C.date.isin(WD)]
bt = wd.groupby(["date", "shift_time", "point", "area"]).min_trip.min().reset_index()
rules = {"base": g(wd), "v2rule": g(wd, "latest_trip"), "cbs": g(wd[wd.terminal == "CBS"]), "best": g(bt),
         "weekend": g(C[C.date.isin(WE)]), "base45": g(wd, th=45), "base75": g(wd, th=75)}
v1 = pd.read_csv(HERE / "data" / "routing" / "step_a_travel_times.csv")
rules["v1"] = v1.assign(gap=v1.status != "OK").rename(columns={"origin": "area", "arrive_by": "shift_time"}) \
    .groupby(["area", "shift_time"]).gap.mean()
G = pd.DataFrame(rules).reset_index().round(3)
G.to_csv(OUT / "gap_exposure.csv", index=False)
# rule disagreement and Slough detail
C["gap_A"] = C.min_trip.isna() | (C.min_trip > 60); C["gap_B"] = C.latest_trip.isna() | (C.latest_trip > 60)
dis = C[C.gap_A != C.gap_B]
dis.to_csv(OUT / "rule_disagreements.csv", index=False)
S = C[(C.area == "Slough") & C.date.isin(WD)].pivot_table(index=["point", "terminal"], columns="shift_time",
                                                           values="min_trip", aggfunc="min")
S.round(0).to_csv(OUT / "slough_decisive_journeys.csv")
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print(f"cells {len(C)}, rule A gaps {C.gap_A.sum()}, rule B gaps {C.gap_B.sum()}, disagree {len(dis)}")
    print(dis.groupby(["area"]).size().to_string())
    for r in ["base", "v2rule", "best", "weekend"]:
        print(r); print(G.pivot(index="area", columns="shift_time", values=r).to_string())
    print("Slough min feasible trip (weekdays)"); print(S.round(0).to_string())

# ---------------------------------------------------------------- shift end (home)
R2 = pd.read_csv(HERE / "data" / "routing" / "home.csv")
R2 = R2[~((R2.point == "Windsor") & (R2.kind == "centre"))]
R2["gap"] = R2.trip_minutes.isna() | (R2.trip_minutes > 60)
H = R2[R2.direction == "home"]
hb = H.groupby(["date", "area", "point", "end_time", "end_kind"]).trip_minutes.min().reset_index()
hb["gap"] = hb.trip_minutes.isna() | (hb.trip_minutes > 60)
HG = pd.DataFrame({"base": H[H.date.isin(WD)].groupby(["area", "end_time", "end_kind"]).gap.mean(),
                   "best": hb[hb.date.isin(WD)].groupby(["area", "end_time", "end_kind"]).gap.mean(),
                   "weekend": H[H.date.isin(WE)].groupby(["area", "end_time", "end_kind"]).gap.mean()}).reset_index().round(3)
HG.to_csv(OUT / "gap_exposure_home.csv", index=False)

# ---------------------------------------------------------------- Fig. 2 heat map (* = gap in the original single-point run)
ORDER = ["Hounslow", "Hillingdon", "Ealing", "Slough", "Richmond", "Windsor", "Staines"]
a = G.pivot(index="area", columns="shift_time", values="base").reindex(ORDER)
a1 = G.pivot(index="area", columns="shift_time", values="v1").reindex(ORDER)
h = HG[HG.end_kind == "model"].pivot(index="area", columns="end_time", values="base").reindex(ORDER)
h = h[["11:00", "13:00", "14:00", "15:00", "16:00", "17:00", "22:00"]]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, m, title, lab in [(axs[0], a, "(a) To work: arrive by shift start", "by "),
                          (axs[1], h, "(b) Home: leave at shift end", "")]:
    ax.imshow(m.values, cmap="Reds", vmin=0, vmax=1.15, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            txt = f"{100*v:.0f}" + ("*" if m is a and a1.values[i, j] == 1 else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
    ax.set_xticks(range(m.shape[1]), [f"{lab}{c}" for c in m.columns], rotation=45, ha="right")
    ax.set_title(title, fontsize=8.5)
axs[0].set_yticks(range(len(ORDER)), ORDER)
fig.tight_layout()
FIG = HERE / "outputs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "fig_gap_exposure.png", dpi=300, bbox_inches="tight")
