# Electric staff shuttles at Heathrow: bus-gap routing and net-carbon model

Code and data behind the report **"Where Buses Fail Heathrow's Shift Workers: Net Carbon Savings of Shift-Timed Electric Staff Shuttles"** (AERO 771 Engineering Sustainability in Aerospace Systems, Khalifa University, Fall 2026).

The study first finds where and when the public bus network fails Heathrow staff, using real timetables (GTFS) and streets (OpenStreetMap). It then estimates whether shift-timed electric shuttles in those gaps give a net carbon saving once the shuttles' own electricity and empty running are counted.

## Files

| File | What it does |
|---|---|
| `routing.py` | r5py routing on BODS GTFS bus timetables and an OpenStreetMap street network: trip times from 24 home points to 3 terminals for 7 shift hours on 4 dated days, to work (every departure 10–120 min before the shift) and home (after the shift ends), plus a GTFS audit of the Slough and Windsor services |
| `gap_exposure.py` | Share of home points, terminals and days in each area and shift hour with no bus trip of 60 min or less, to work and home; draws the bus-gap heat map (Fig. 2) |
| `shuttle_model.py` | Demand, trips and fleet; car emissions avoided minus shuttle electricity; break-even occupancy and switching rate; tornado; bounding cases; 10,000-draw Monte Carlo with correlated inputs; rank sensitivity; five service and policy scenarios; gap-rule, routing-rule and rail tests; vehicle and battery production screening. `--marginal` reruns it with a marginal electricity factor |
| `run_all.py` | Runs the steps in order; `--check` confirms the results are reproduced; `--routing` reruns the routing first |
| `inputs.json` | Every model input with value, unit, evidence label ([P] published, [H] calculated, [A] assumed), source with page and low/high range |
| `data/routing/` | Routing results from `routing.py` (GTFS feed dated 22 Oct 2026): `to_work.csv`, `home.csv`, `feed_validity.csv` and the GTFS audit. `step_a_travel_times.csv` is an earlier single-weekday, town-centre run, used for comparison |
| `outputs/gap_cells/` | Gap shares by area and hour (`gap_exposure.csv` is the model input) |
| `outputs/main/` | All model results used in the report; `run_log.txt` is the printed summary |
| `outputs/marginal/` | The same results with the marginal electricity factor |
| `outputs/figures/` | Bus-gap heat map (`fig_gap_exposure.png`) |

## How to run

Requires Python 3.10 or newer.

```bash
git clone https://github.com/lalumuhamadalhadad/heathrow-electric-staff-shuttles.git
cd heathrow-electric-staff-shuttles
pip install -r requirements.txt
python run_all.py --check
```

This starts from the routing results in `data/routing/`, so it needs no Java or raw data, and takes well under a minute. The last line should read `Reproducibility check: 39 CSV files compared, 0 different.` The Monte Carlo uses a fixed seed (771), so results are deterministic. Tested with Python 3.13, pandas 3.0, numpy 2.5, scipy 1.18 and matplotlib 3.11.

## Re-running the routing (optional)

The raw files are large and are not stored in this repository:

1. **GTFS timetables**: from the [Bus Open Data Service](https://data.bus-data.dft.gov.uk/) (Department for Transport), download the GTFS files for the **London** and **South East** regions.
2. **OpenStreetMap**: an `.osm.pbf` extract covering west −0.70, south 51.38, east −0.25, north 51.60 (for example from [BBBike](https://extract.bbbike.org/)).
3. Put both in `raw_data/` (ignored by git), install Java 21 and `pip install -r requirements-routing.txt`, then run `python run_all.py --routing`.

The routing takes a few hours. Timetables change, so a fresh download will not match the October 2026 results exactly.

## Key results

Western corridors (Windsor, Staines, Slough), fixed-route electric minibus, 20% switching rate, location-based electricity:

| Result | Value | File |
|---|---|---|
| Central net saving | 202 t CO2e/yr (56 loaded trips/day, peak fleet 12) | `outputs/main/summary.csv` |
| Monte Carlo median (5–95%) | 157 t (78–262 t) | `outputs/main/montecarlo.csv` |
| Marginal electricity factor (×1.25) | 183 t | `outputs/marginal/summary.csv` |
| After vehicle and battery production (screening) | about 118–145 t | `outputs/main/production_check.csv` |

## Core equations

For corridor *c* and shift hour *h*:

1. Solo drivers in a gap cell: G<sub>c,h</sub> = N · o<sub>c</sub> · a<sub>h</sub> · s · g<sub>c,h</sub>
2. Switchers: R<sub>c</sub> = α · Σ<sub>h</sub> G<sub>c,h</sub>
3. Loaded trips per day: 2 · Σ<sub>h</sub> ⌈riders<sub>c,h</sub> / (capacity × design load)⌉
4. Car emissions avoided: R<sub>c</sub> · 2D · d<sub>c</sub> · F<sub>car</sub>
5. Shuttle emissions: annual trips · k · d<sub>c</sub> · (1 + r) · e · G<sub>elec</sub>
6. Break-even occupancy: O* = k(1 + r) e G<sub>elec</sub> / F<sub>car</sub>

## Data sources

| Data | Source | Licence |
|---|---|---|
| Bus and coach timetables (GTFS) | Bus Open Data Service, Department for Transport | Open Government Licence v3.0 |
| Street network | © OpenStreetMap contributors | ODbL 1.0 |
| Emission factors | DESNZ greenhouse gas conversion factors 2025 | Open Government Licence v3.0 |
| Staff numbers, home areas, arrival times, mode share, inventory | Heathrow Travel Report 2025 and Sustainability Data Book 2025, cited by page in `inputs.json` | quoted figures only |
| Shuttle energy, switching evidence, vehicle and battery production | peer-reviewed literature cited in `inputs.json` and the report | quoted figures only |

The files in `data/routing/` are derived from the GTFS and OpenStreetMap data by `routing.py`; they are not copies of the source datasets and contain no personal data.

## Licence

Code: [MIT](LICENSE). Derived data remain subject to the source licences above.
