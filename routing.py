"""Step A: bus routing with r5py on GTFS timetables and an OpenStreetMap street network.

For 24 home points (town centres + neighbourhoods in seven areas), 3 Heathrow destinations
(Central Bus Station, T4, T5), 7 shift hours and 4 dated days (Tue 27 and Thu 29 Oct, Sat 31 Oct,
Sun 1 Nov 2026), r5py computes bus/coach trip times (walk + wait at stop + ride):

  1. GTFS audit: feed validity dates and the services calling near the Slough and Windsor points,
     de-duplicated across the London and South East feeds.
  2. To work: the trip time for every departure 10-120 min before the shift start, so
     gap_exposure.py can apply the gap rule (no feasible trip of 60 min or less)  -> to_work.csv
  3. Home: the shortest trip home when leaving the terminal 0-30 min after the shift ends
     (9 h after the start; 23:00 and 00:00 ends as a late-shift check)              -> home.csv
  4. Detailed itineraries (routes used) for decisive Slough journeys, if r5py supports it.

Raw data (not in the repository, see README): BODS GTFS zips for London and South East and an
OpenStreetMap .osm.pbf extract, in raw_data/ (or --data / HEATHROW_RAW_DATA). Needs Java 21 and
the packages in requirements-routing.txt.
Run:  python routing.py [--data PATH_TO_raw_data] [--quick] [--audit-only]
Outputs: data/routing/
"""
import argparse, datetime as dt, math, os, shutil, sys, tempfile, zipfile
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--audit-only", action="store_true")
ARGS = ap.parse_args()
cands = [Path(ARGS.data)] if ARGS.data else [Path(os.environ.get("HEATHROW_RAW_DATA", HERE / "raw_data"))]
DATA = next((c for c in cands if c.exists() and list(c.glob("*.pbf"))), None)
if DATA is None:
    sys.exit(f"Raw data not found; tried {cands}. Pass --data <folder>.")
OUT = HERE / "data" / "routing"; OUT.mkdir(parents=True, exist_ok=True)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

OSM = sorted(DATA.glob("*.pbf"))[0]
GTFS = [g for g in sorted(DATA.glob("*.zip")) if "all" not in g.stem.lower()]

# home points: town centre + neighbourhood points per area [A]
POINTS = [
    ("Hounslow", "Hounslow", "centre", 51.4675, -0.3616), ("Feltham", "Hounslow", "neighbourhood", 51.4470, -0.4090),
    ("Cranford", "Hounslow", "neighbourhood", 51.4830, -0.4140), ("Hillingdon", "Hillingdon", "centre", 51.5462, -0.4787),
    ("Hayes", "Hillingdon", "neighbourhood", 51.5030, -0.4210), ("West Drayton", "Hillingdon", "neighbourhood", 51.5080, -0.4720),
    ("Ealing", "Ealing", "centre", 51.5130, -0.3089), ("Southall", "Ealing", "neighbourhood", 51.5100, -0.3760),
    ("Acton", "Ealing", "neighbourhood", 51.5080, -0.2700), ("Slough", "Slough", "centre", 51.5105, -0.5950),
    ("Langley", "Slough", "neighbourhood", 51.5050, -0.5480), ("Cippenham", "Slough", "neighbourhood", 51.5150, -0.6330),
    ("Britwell", "Slough", "neighbourhood", 51.5330, -0.6280), ("Richmond", "Richmond", "centre", 51.4613, -0.3037),
    ("Twickenham", "Richmond", "neighbourhood", 51.4470, -0.3290), ("Teddington", "Richmond", "neighbourhood", 51.4270, -0.3320),
    ("Windsor", "Windsor", "centre", 51.4839, -0.6044), ("Dedworth", "Windsor", "neighbourhood", 51.4800, -0.6330),
    ("Old Windsor", "Windsor", "neighbourhood", 51.4630, -0.5750), ("Datchet", "Windsor", "neighbourhood", 51.4840, -0.5790),
    ("Staines", "Staines", "centre", 51.4340, -0.5110), ("Ashford", "Staines", "neighbourhood", 51.4340, -0.4640),
    ("Stanwell", "Staines", "neighbourhood", 51.4570, -0.4730), ("Egham Hythe", "Staines", "neighbourhood", 51.4300, -0.5280),
]
DEST = [("CBS", 51.4713, -0.4530), ("T4", 51.4590, -0.4465), ("T5", 51.4700, -0.4880)]
SHIFT_STARTS = ["02:00", "04:00", "05:00", "06:00", "07:00", "08:00", "13:00"]
DATES = {"Tue 27 Oct 2026": dt.date(2026, 10, 27), "Thu 29 Oct 2026": dt.date(2026, 10, 29),
         "Sat 31 Oct 2026": dt.date(2026, 10, 31), "Sun 1 Nov 2026": dt.date(2026, 11, 1)}
if ARGS.quick:
    DATES = dict(list(DATES.items())[:1])

# ---------------------------------------------------------------- 1. feed validity + de-duplicated audit
def km(a, b, c, d):
    p = math.pi / 180
    h = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))

def active(z, day):
    n = z.namelist(); a = set(); d = day.strftime("%Y%m%d")
    if "calendar.txt" in n:
        cal = pd.read_csv(z.open("calendar.txt"), dtype=str)
        wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][day.weekday()]
        a = set(cal.loc[(cal[wd] == "1") & (cal.start_date <= d) & (cal.end_date >= d), "service_id"])
    if "calendar_dates.txt" in n:
        cd = pd.read_csv(z.open("calendar_dates.txt"), dtype=str)
        a |= set(cd.loc[(cd.date == d) & (cd.exception_type == "1"), "service_id"])
        a -= set(cd.loc[(cd.date == d) & (cd.exception_type == "2"), "service_id"])
    return a

feed_rows, aud = [], []
AREAS_AUDIT = {"Slough": [p for p in POINTS if p[1] == "Slough"], "Windsor": [p for p in POINTS if p[1] == "Windsor"]}
for g in GTFS:
    with zipfile.ZipFile(g) as z:
        n = z.namelist()
        info = dict(feed=g.name, file_modified=dt.datetime.fromtimestamp(g.stat().st_mtime).strftime("%Y-%m-%d"))
        if "feed_info.txt" in n:
            fi = pd.read_csv(z.open("feed_info.txt"), dtype=str).iloc[0].to_dict()
            info.update({k: fi.get(k) for k in ("feed_publisher_name", "feed_start_date", "feed_end_date", "feed_version")})
        if "calendar.txt" in n:
            cal = pd.read_csv(z.open("calendar.txt"), dtype=str)
            info.update(calendar_min_start=cal.start_date.min(), calendar_max_end=cal.end_date.max())
        feed_rows.append(info)
        trips = pd.read_csv(z.open("trips.txt"), dtype=str, usecols=lambda c: c in ("route_id", "service_id", "trip_id"))
        routes = pd.read_csv(z.open("routes.txt"), dtype=str)
        stops = pd.read_csv(z.open("stops.txt"), dtype=str)
        stops["lat"] = stops.stop_lat.astype(float); stops["lon"] = stops.stop_lon.astype(float)
        near_h = stops[[min(km(r.lat, r.lon, d[1], d[2]) for d in DEST) <= 1.0 for r in stops.itertuples()]]
        NEAR = {}
        for area, pts in AREAS_AUDIT.items():
            for p in pts:
                nr = stops[[km(r.lat, r.lon, p[3], p[4]) <= 0.6 for r in stops.itertuples()]]
                if len(nr):
                    NEAR[(area, p[0])] = set(nr.stop_id)
        if not NEAR:
            continue
        keep = set().union(*NEAR.values()) | set(near_h.stop_id)
        st = []
        for ch in pd.read_csv(z.open("stop_times.txt"), dtype=str, chunksize=2_000_000,
                              usecols=["trip_id", "stop_id", "arrival_time", "departure_time", "stop_sequence"]):
            st.append(ch[ch.stop_id.isin(keep)])
        st = pd.concat(st).merge(trips, on="trip_id")
        st["h"] = st.stop_id.isin(near_h.stop_id); st["seq"] = st.stop_sequence.astype(int)
        for lbl, day in DATES.items():
            s_day = st[st.service_id.isin(active(z, day))]
            for (area, pname), ids in NEAR.items():
                s_day = s_day.assign(o=s_day.stop_id.isin(ids))
                for tid, x in s_day[s_day.trip_id.isin(s_day.loc[s_day.o, "trip_id"])].groupby("trip_id"):
                    if not x.h.any():
                        continue
                    o = x[x.o].sort_values("seq").iloc[0]; hh = x[x.h & (x.seq > o.seq)]
                    if hh.empty:
                        continue
                    hh = hh.sort_values("seq").iloc[-1]
                    r = routes[routes.route_id == o.route_id].iloc[0]
                    hs = near_h[near_h.stop_id == hh.stop_id].stop_name.iloc[0]
                    aud.append(dict(area=area, point=pname, date=lbl, feed=g.name, route=r.get("route_short_name"),
                                    dep_near_point=o.departure_time, arr_heathrow=hh.arrival_time, heathrow_stop=hs,
                                    ride_min=(pd.to_timedelta(hh.arrival_time) - pd.to_timedelta(o.departure_time)).total_seconds() / 60))
pd.DataFrame(feed_rows).to_csv(OUT / "feed_validity.csv", index=False)
A = pd.DataFrame(aud)
A.to_csv(OUT / "audit_trips_raw.csv", index=False)
if len(A):
    D = A.drop_duplicates(["area", "point", "date", "route", "dep_near_point", "arr_heathrow"])   # same trip in both feeds
    D.to_csv(OUT / "audit_trips_dedup.csv", index=False)
    S = D.groupby(["area", "point", "date", "route"]).agg(trips=("arr_heathrow", "size"), first_arr=("arr_heathrow", "min"),
                                                          last_arr=("arr_heathrow", "max"), min_ride=("ride_min", "min"),
                                                          stops=("heathrow_stop", lambda v: " | ".join(sorted(set(v))))).reset_index()
    S.to_csv(OUT / "audit_routes_summary.csv", index=False)
    log("Feeds:\n" + pd.DataFrame(feed_rows).to_string(index=False))
    log(f"Audit: {len(A)} raw rows, {len(D)} after de-duplication across feeds")
    log(S[S.date == "Tue 27 Oct 2026"].to_string(index=False))
if ARGS.audit_only:
    (OUT / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8"); sys.exit()

# ---------------------------------------------------------------- 2. to work: r5py, raw per departure offset
def find_java_home():
    import re
    if os.environ.get("JAVA_HOME"):
        return
    roots = [Path(r"C:\Program Files\Eclipse Adoptium"), Path(r"C:\Program Files\Java"), Path(r"C:\Program Files\Microsoft"),
             Path.home() / ".p2" / "pool" / "plugins", Path("/usr/lib/jvm")]
    for root in roots:
        if root.exists():
            for jdk in sorted(root.iterdir(), reverse=True):
                for home in (jdk, jdk / "jre"):
                    if "21" in jdk.name and ((home / "bin" / "server" / "jvm.dll").exists() or list(home.glob("lib/server/libjvm.*"))):
                        os.environ["JAVA_HOME"] = str(home); return
find_java_home()
log(f"JAVA_HOME = {os.environ.get('JAVA_HOME')}")
sys.argv = sys.argv[:1]
import geopandas as gpd
import r5py
from shapely.geometry import Point
LOCAL = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "heathrow_step_a"; LOCAL.mkdir(parents=True, exist_ok=True)
def to_local(p):
    q = LOCAL / p.name
    if not q.exists() or q.stat().st_size != p.stat().st_size:
        shutil.copy2(p, q)
    return q
network = r5py.TransportNetwork(str(to_local(OSM)), [str(to_local(g)) for g in GTFS])
def gdf(rows):
    return gpd.GeoDataFrame({"id": [r[0] for r in rows]}, geometry=[Point(r[-1], r[-2]) for r in rows], crs="EPSG:4326")
HOMES, TERMS = gdf(POINTS), gdf(DEST)
MODES = [r5py.TransportMode.TRANSIT, r5py.TransportMode.WALK]
NQ = 0
def ttm(depart, max_min):
    global NQ; NQ += 1
    kw = dict(origins=HOMES, destinations=TERMS, departure=depart, departure_time_window=dt.timedelta(minutes=5),
              transport_modes=MODES, max_time=dt.timedelta(minutes=max_min))
    m = r5py.TravelTimeMatrix(network, **kw) if hasattr(r5py, "TravelTimeMatrix") else r5py.TravelTimeMatrixComputer(network, **kw).compute_travel_times()
    return m
GRID = list(range(10, 121, 10))
raw = []
for lbl, day in DATES.items():
    for s in SHIFT_STARTS:
        shift = dt.datetime.combine(day, dt.time(*map(int, s.split(":"))))
        for b in GRID:
            m = ttm(shift - dt.timedelta(minutes=b), b)
            m = m.assign(date=lbl, shift_time=s, minutes_before=b)
            raw.append(m)
        log(f"{lbl} arrive by {s}: done ({NQ} queries)")
RAW = pd.concat(raw, ignore_index=True)
RAW.to_csv(OUT / "to_work.csv", index=False)

# ---------------------------------------------------------------- 3. trips home after the shift
SHIFT_LEN_H = 9                       # same as inputs.json shift_length_h (8 h shift + break)
EXTRA_ENDS = ["23:00", "00:00"]       # late-shift ends, sensitivity only
def ttm_home(depart):
    global NQ; NQ += 1
    kw = dict(origins=TERMS, destinations=HOMES, departure=depart, departure_time_window=dt.timedelta(minutes=5),
              transport_modes=MODES, max_time=dt.timedelta(minutes=120))
    m = r5py.TravelTimeMatrix(network, **kw) if hasattr(r5py, "TravelTimeMatrix") else r5py.TravelTimeMatrixComputer(network, **kw).compute_travel_times()
    return m.set_index(["from_id", "to_id"])["travel_time"]
home = []
for lbl, day in DATES.items():
    ends = [(dt.datetime.combine(day, dt.time(*map(int, s.split(":")))) + dt.timedelta(hours=SHIFT_LEN_H), s, "model")
            for s in SHIFT_STARTS]
    ends += [(dt.datetime.combine(day, dt.time(*map(int, e.split(":")))) + dt.timedelta(days=e == "00:00"), None, "late")
             for e in EXTRA_ENDS]
    for end, s, kind_end in ends:
        res = {w: ttm_home(end + dt.timedelta(minutes=w)) for w in (0, 10, 20, 30)}   # wait 0-30 min at the terminal
        for p in POINTS:
            for d in DEST:
                vals = [w + res[w].get((d[0], p[0])) for w in res if pd.notna(res[w].get((d[0], p[0])))]
                t = min(vals) if vals else None
                home.append(dict(date=lbl, direction="home", shift_time=s, end_time=end.strftime("%H:%M"),
                                 end_kind=kind_end, point=p[0], area=p[1], kind=p[2], terminal=d[0],
                                 trip_minutes=t,
                                 status="no connection" if t is None else ("OK" if t <= 60 else "over 60 min")))
        log(f"{lbl} leave at {end:%H:%M}: done ({NQ} queries)")
pd.DataFrame(home).to_csv(OUT / "home.csv", index=False)

# ---------------------------------------------------------------- 4. detailed itineraries for decisive Slough journeys
try:
    rows = []
    sel = [p for p in POINTS if p[0] in ("Britwell", "Cippenham", "Slough", "Langley")]
    for lbl in ["Tue 27 Oct 2026"]:
        for s in ["02:00", "05:00", "07:00", "13:00"]:
            shift = dt.datetime.combine(DATES[lbl], dt.time(*map(int, s.split(":"))))
            for d in DEST:
                it = r5py.DetailedItineraries(network, origins=gdf(sel), destinations=gdf([d] * len(sel)),
                                              departure=shift - dt.timedelta(minutes=90),
                                              departure_time_window=dt.timedelta(minutes=10), transport_modes=MODES)
                df = pd.DataFrame(it.drop(columns="geometry", errors="ignore"))
                df["date"], df["shift_time"] = lbl, s
                rows.append(df)
    IT = pd.concat(rows, ignore_index=True)
    IT.to_csv(OUT / "slough_itineraries.csv", index=False)
    log(f"Itineraries saved: {len(IT)} legs")
except Exception as e:
    log(f"Itineraries skipped: {type(e).__name__}: {e}")
log(f"Total r5py queries: {NQ}")
(OUT / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
log(f"Saved to {OUT}")
