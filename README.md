# smio-clrp

Instance generator and solution verifier for the
**SMIO-Hexaly Location Routing Challenge Monterrey 2026**.

This repo ships the Capacitated Location Routing Problem (CLRP) instance
**generator** and the standalone solution **verifier** for the challenge,
plus a public **mock instance set** teams can develop against. The official
competition instances themselves are maintained privately by the organizers
and are not distributed here. The authoritative problem definition, file
formats, and verifier semantics live in [`SPEC.md`](SPEC.md); the design
rationale is in [`RATIONALE.md`](RATIONALE.md).

## What's in the box

Two installable packages:

| Package | Purpose | Dependencies |
|---|---|---|
| `smio_clrp` | Instance generator: synthetic COORDS (small/medium) and OSRM-backed FULL_MATRIX (large, ZMM). | numpy + the `[generator]` extras (scipy, shapely, pyproj, httpx, click, pyyaml) |
| `smio_clrp_verify` | Standalone solution verifier. Stdlib only — meant for participants to embed in their own CI. | (none) |

Two production CLIs (registered as console scripts on install):

```text
smio-clrp-generate  --config <yaml> --out <dir> [--seed-base N]
                    [--osrm-url URL] [--skip-full-matrix]
                    [--osrm-max-points N]

smio-clrp-verify    <instance.txt> <solution.sol.txt>
```

A handful of dev tools in [`scripts/`](scripts/) (not part of the shipped
packages, optional features):

| Script | What it does |
|---|---|
| `mip_solve.py` | Gurobi MIP solver for tiny instances; used to MIP-validate small fixtures and confirm the verifier matches the optimum |
| `mock_osrm.py` | Haversine-based `OSRMClient` stand-in for running the FULL_MATRIX pipeline without Docker |
| `generate_demo.py` | Wires `mock_osrm` into the ZMM pipeline; produces FULL_MATRIX instances offline |
| `build_zmm_geojson.py` | Filters and clips a Geofabrik OSM PBF down to the ZMM landuse polygons the generator samples from |
| `plot_instance.py` | Quick matplotlib visualization of any instance, with optional OSM basemap for ZMM |

## Quick start

```bash
# 1. Install the package + all extras you need.
pip install -e ".[generator,dev]"

# 2. Run the test suite (no Docker needed — uses fixtures end-to-end).
pytest

# 3. Generate the public mock instance set (COORDS, ~10 instances). Seconds.
smio-clrp-generate --config configs/mock-2026.yaml \
                   --out instances/mock \
                   --skip-full-matrix

# 4. Verify a hand-written solution against the bundled fixture.
smio-clrp-verify tests/fixtures/instances/tiny_coords.txt \
                 tests/fixtures/solutions/tiny_coords.sol.txt
```

For large FULL_MATRIX instances (real ZMM road distances) see
[Producing FULL_MATRIX instances](#producing-full_matrix-instances)
below — those need a live OSRM container. Public ZMM warm-ups are
configured in [`configs/sample-zmm.yaml`](configs/sample-zmm.yaml).

### Notes on invocation

`smio-clrp-generate` and `smio-clrp-verify` are console scripts registered
by `pip install -e .` (entry points in [`pyproject.toml`](pyproject.toml)
under `[project.scripts]`). If they're not on your `PATH` after install
(common when the venv isn't activated), the equivalent module form works
the same way:

```bash
python -m smio_clrp.cli         --config configs/sample.yaml --out instances/sample --skip-full-matrix
python -m smio_clrp_verify.cli  <instance.txt> <solution.sol.txt>
```

Activate your venv first:

```bash
# POSIX (bash/zsh)
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Append `--help` to either CLI for the full flag list. Running the
verifier as a library:

```python
from smio_clrp_verify import verify
result = verify("instance.txt", "solution.sol.txt")
print(result.feasible, result.recomputed_cost, result.errors)
```

To run only the verifier's tests: `pytest tests/test_verify.py -q`.

## Configs

Four YAML configs ship with the repo, each with a different purpose:

| Config | Entries | Purpose |
|---|---|---|
| [`configs/mock-2026.yaml`](configs/mock-2026.yaml) | 10 | **Public mock set.** COORDS instances spanning the loose / moderate / tight / asymmetric tightness regimes plus several spatial and demand structures — representative of the official set but with disjoint seeds and different sizes. Develop and tune against these. |
| [`configs/sample.yaml`](configs/sample.yaml) | 3 | Small COORDS warm-ups (all loose) — the minimal smoke-test config. |
| [`configs/sample-zmm.yaml`](configs/sample-zmm.yaml) | 3 | Small FULL_MATRIX warm-ups (n=300, 500, 800) using **real** OSRM road distances. Disjoint seed range. |
| [`configs/demo-large.yaml`](configs/demo-large.yaml) | 2 | Pipeline demonstrators using `HaversineMockOSRM` (fake distances, no Docker). Useful for CI and contributors without OSRM. |

All four have the same shape (see SPEC §4.3 for the axis catalog: spatial,
depot positioning, demand distribution, ρ targets). The official 30-instance
competition set is **not** in this repo — it is maintained privately by the
organizers (SPEC §4.4); the mock set above is what you develop against.

## Producing FULL_MATRIX instances

Large-scale instances embed real Monterrey road distances obtained from a
self-hosted [OSRM](https://project-osrm.org) container. This is a one-time
build: once a FULL_MATRIX instance is generated, its matrix is baked into
the `.txt` file and consumers (competition teams) never need to run OSRM
themselves.

### Why self-hosted OSRM

Each large instance computes a `(m+n) × (m+n)` distance matrix —
2-10 million entries. Three forces drove the self-hosted choice:

1. **Cost.** Google Maps Distance Matrix is roughly $5 / 1000 entries.
   At ~6M entries per instance × 10 instances, that's ~$300k for a single
   regeneration. Self-hosted is free.
2. **Rate limits.** Commercial APIs cap requests per second. A full
   matrix would take days against any free tier and bake throttling
   randomness into the artifact.
3. **Reproducibility.** Pinning `osm_extract` (the OSM snapshot date) in
   the config means anyone with the same Geofabrik PBF can regenerate
   bit-identical matrices. Commercial APIs offer no such guarantee.

OSRM's MLD (Multi-Level Dijkstra) algorithm answers Table queries in a
few milliseconds each after a one-time preprocessing pass. The pipeline
chunks our matrix queries into 100×100 sub-matrices via OSRM's
`sources=` / `destinations=` URL parameters so URLs stay under typical
8 KB limits — see `OSRMContainer._chunked_request` in
[`src/smio_clrp/osrm.py`](src/smio_clrp/osrm.py).

### Prerequisites

- Docker (Docker Desktop on Windows/macOS, native on Linux)
- ~5-10 GB of disk for the OSM extract plus OSRM's preprocessed graph
- ~4-8 GB of RAM during preprocessing (more for the full Mexico extract)
- The Python package installed (`pip install -e ".[generator]"`)

### Full pipeline

The flow has four discrete steps. Steps 1-3 are one-time; step 4 runs
each time you generate.

#### Step 1 — Get the OSM data

Geofabrik publishes daily extracts. **Mexico isn't split by state**, so
two options:

```bash
# Option A: download all of Mexico (~700 MB, slower OSRM preprocessing).
wget https://download.geofabrik.de/north-america/mexico-latest.osm.pbf -O data/mexico-latest.osm.pbf

# Option B: clip Mexico down to Nuevo León first via osmium-tool
# (~3 min extra, but ~10× smaller PBF and ~10× faster OSRM preprocess).
docker run --rm -v "$PWD/data:/data" stefda/osmium-tool \
    osmium extract -b -101.2,23.2,-98.4,27.8 \
    /data/mexico-latest.osm.pbf -o /data/nuevo-leon.osm.pbf
```

Substitute the bigger or smaller PBF in the steps below depending on
which you chose.

#### Step 2 — Build the ZMM landuse GeoJSON

Customer/depot sampling needs `landuse=residential|commercial|industrial`
polygons clipped to the ZMM bounding region (SPEC §5.2). One script
handles it via Docker osmium:

```bash
python scripts/build_zmm_geojson.py \
    --pbf data/mexico-latest.osm.pbf \
    --out data/zmm-landuse.geojson
```

Output: ~4 MB GeoJSON with ~3000 residential/commercial polygons and
~800 industrial polygons across the 14 ZMM municipios. The exact bounding
box used by the script is in
[`scripts/build_zmm_geojson.py`](scripts/build_zmm_geojson.py)
(`ZMM_BBOX`).

#### Step 3 — Preprocess the OSRM graph

Three commands, one Docker image, all `--rm`:

PowerShell (Windows):
```powershell
docker run --rm -v "${PWD}/data:/data" osrm/osrm-backend:latest `
    osrm-extract -p /opt/car.lua /data/mexico-latest.osm.pbf

docker run --rm -v "${PWD}/data:/data" osrm/osrm-backend:latest `
    osrm-partition /data/mexico-latest.osrm

docker run --rm -v "${PWD}/data:/data" osrm/osrm-backend:latest `
    osrm-customize /data/mexico-latest.osrm
```

bash:
```bash
docker run --rm -v "$PWD/data:/data" osrm/osrm-backend:latest \
    osrm-extract -p /opt/car.lua /data/mexico-latest.osm.pbf
docker run --rm -v "$PWD/data:/data" osrm/osrm-backend:latest \
    osrm-partition /data/mexico-latest.osrm
docker run --rm -v "$PWD/data:/data" osrm/osrm-backend:latest \
    osrm-customize /data/mexico-latest.osrm
```

Total time: ~15 min for Nuevo León clip, ~30-60 min for full Mexico.

#### Step 4 — Start `osrm-routed` and generate

The HTTP server stays running while the generator queries it:

```powershell
# PowerShell — leave this terminal open
docker run -p 5000:5000 -v "${PWD}/data:/data" osrm/osrm-backend:latest `
    osrm-routed --algorithm=mld /data/mexico-latest.osrm
```

In another terminal, smoke-test:
```bash
curl "http://localhost:5000/route/v1/driving/-100.30,25.67;-100.32,25.72"
```
Should return JSON starting with `{"code":"Ok"...`.

Then run the generator:
```bash
# The ZMM samples (3 FULL_MATRIX instances, ~3 min total against OSRM).
smio-clrp-generate --config configs/sample-zmm.yaml --out instances/sample

# Any config mixing COORDS and FULL_MATRIX entries works the same way:
# COORDS entries are emitted instantly, FULL_MATRIX entries hit OSRM.
```

The CLI dispatches per-entry on `distance_format`:
- `COORDS` entries → synthetic generator, no OSRM call.
- `FULL_MATRIX` entries → ZMM polygon sampling + OSRM table query +
  UTM 14N projection of the stored coordinates.

### Without Docker / OSRM (development only)

For pipeline testing without standing up a real OSRM container, the
[`HaversineMockOSRM`](scripts/mock_osrm.py) class implements the
`OSRMClient` protocol structurally and produces scaled-haversine
distances with a small asymmetric perturbation. Driver script:

```bash
python scripts/generate_demo.py --config configs/demo-large.yaml \
                                --out instances/demo
```

**These outputs are not real Monterrey distances** and should not be
treated as competition artifacts — the pattern of asymmetry / TI
violations / detour lengths only matches what real OSRM produces in
*shape*, not in *values*.

## Verifying solutions

The verifier (`smio_clrp_verify`) is a standalone stdlib-only package
designed for participants to embed in their own CI. CLI:

```bash
smio-clrp-verify <instance.txt> <solution.sol.txt>
```

Exit code 0 if feasible, 1 if not. Diagnostics on stderr identify which
SPEC §3.2 check failed and the offending IDs. Library API:

```python
from smio_clrp_verify import verify

result = verify("instance.txt", "solution.sol.txt")
print(result.feasible, result.recomputed_cost, result.errors)
```

The verifier:
- Recomputes the cost from scratch and checks it against the reported
  one (1e-4 absolute tolerance).
- Does **not** assume triangle inequality (real OSRM matrices have
  occasional violations near extract boundaries).
- For COORDS, applies pairwise rounding *before* summation
  (SPEC §1.5 — normative).

## Visualizing instances

Quick matplotlib plotter in `scripts/plot_instance.py`. Single CLI for
both COORDS and FULL_MATRIX:

```bash
# COORDS — no basemap (synthetic [0, 1000]^2)
python scripts/plot_instance.py instances/mock/mock_small_loose.txt -o out.png

# With a solution overlay (routes colored by depot)
python scripts/plot_instance.py instances/mock/mock_small_loose.txt \
    --solution my_solution.sol.txt -o out.png

# ZMM with OpenStreetMap basemap (requires `pip install contextily`).
# Generate a FULL_MATRIX instance first (configs/sample-zmm.yaml + OSRM).
python scripts/plot_instance.py instances/sample/sample_zmm_small.txt \
    --basemap -o out.png
```

Customer dots are sized by demand, depot squares by capacity. With a
solution provided, routes are drawn as colored polylines, one color per
depot.

## Development

```bash
pip install -e ".[generator,dev]"

# Lint + format + typecheck + test, one shot
ruff check src tests
ruff format --check src tests
mypy src/smio_clrp_verify   # strict
mypy src/smio_clrp          # non-strict
pytest --cov=smio_clrp --cov=smio_clrp_verify
```

Tests use fixtures end-to-end and require **no Docker, no OSRM, no
Gurobi**. Optional `[mip]` extra (`pip install -e ".[mip]"`) installs
`gurobipy` and enables the MIP-validation tests; they auto-skip otherwise.

## Project layout

```text
smio-clrp/
├── pyproject.toml               # Two packages, four optional extras
├── README.md                    # This file
├── SPEC.md                      # Authoritative problem & format spec
├── RATIONALE.md                 # Design rationale (the "why" behind §SPEC)
├── LICENSE                      # MIT (code)
├── NOTICE                       # ODbL/CC0 attribution for instance files
│
├── src/
│   ├── smio_clrp/               # Instance generator (heavy deps)
│   │   ├── instance.py          #   Dataclasses (Instance, Depot, Customer, Route, Solution)
│   │   ├── io.py                #   Read/write the CLRP file format
│   │   ├── spatial.py           #   Customer/depot placement axes (SPEC §4.3)
│   │   ├── demands.py           #   Demand distributions (uniform/bimodal/cluster-prop)
│   │   ├── capacities.py        #   ρ-targeted W_i and V_i sampling
│   │   ├── distances.py         #   Euclidean (math.sqrt) for COORDS
│   │   ├── osrm.py              #   OSRMClient protocol + Container + Fixture
│   │   ├── zmm.py               #   ZMM polygon sampling + FULL_MATRIX assembly
│   │   ├── screen.py            #   Feasibility + triviality screen (SPEC §5.4)
│   │   ├── generator.py         #   Top-level generate_instance + InstanceConfig
│   │   └── cli.py               #   smio-clrp-generate
│   │
│   └── smio_clrp_verify/        # Solution verifier (stdlib only)
│       ├── verify.py            #   verify() + VerificationResult
│       └── cli.py               #   smio-clrp-verify
│
├── configs/                     # YAML configs (see "Configs" above)
├── scripts/                     # Dev tools, NOT part of the shipped package
├── tests/                       # ~140 tests, runnable without Docker/Gurobi
└── instances/                   # Generated artifacts
    ├── mock/                    #   Shipped: output of mock-2026.yaml (COORDS)
    └── sample/                  #   Output of sample.yaml + sample-zmm.yaml (gitignored)
```

## License

Code: MIT (see [`LICENSE`](LICENSE)).

Synthetic COORDS instance files are released under CC0. FULL_MATRIX
instances derived from OpenStreetMap data are distributed under the
Open Database License (ODbL) v1.0 — every emitted FULL_MATRIX file
carries `# license=ODbL` as a comment line. See [`NOTICE`](NOTICE) for
attribution text.
