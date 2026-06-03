# SMIO–Hexaly CLRP Challenge — Generator & Verifier Spec

**Version:** 0.1 (internal spec, pre-implementation)
**Scope:** Python package(s) that generate 30 official CLRP instances for the SMIO–Hexaly Location Routing Challenge 2026, plus a standalone solution verifier.
**Authoritative for:** file formats, instance design, verifier semantics, repo layout.
**Out of scope:** competition web platform, leaderboard, submission handling.

---

## 1. Problem: Capacitated Location Routing Problem (CLRP)

### 1.1 Sets

- `I = {1, ..., m}` — potential depot locations.
- `J = {1, ..., n}` — customers.
- Node index space: depots `1..m`, then customers `m+1..m+n`. All references in the distance matrix and solution file use this global 1-based indexing.

### 1.2 Parameters

**Depots** (`i ∈ I`):
- `(x_i^d, y_i^d)` — coordinates.
- `f_i` — fixed opening cost (non-negative real).
- `W_i` — capacity, maximum total demand served (positive integer).
- `V_i` — maximum number of vehicles from depot `i` (positive integer).

**Customers** (`j ∈ J`):
- `(x_j^c, y_j^c)` — coordinates.
- `q_j` — demand (strictly positive integer).

**Fleet:**
- `Q` — vehicle capacity (positive integer, identical for all vehicles).
- `g` — fixed cost per dispatched route (non-negative real).

**Distances:**
- `d_{ab}` for all `a, b ∈ I ∪ J`.
- COORDS mode: `d_{ab} = round(sqrt((x_a - x_b)^2 + (y_a - y_b)^2), 1)`. **Symmetric.**
- FULL_MATRIX mode: distances read from the instance file as provided. **May be asymmetric** (real road distances).

### 1.3 Decisions

- `y_i ∈ {0, 1}` — depot open.
- Customer assignment — each customer to exactly one open depot.
- Route design — set of routes `K`, each `R_k = (depot, j_1, j_2, ..., j_L, depot)`.

### 1.4 Constraints

1. Each customer in exactly one route.
2. Each route starts and ends at the same open depot; all customers on a route are assigned to that depot.
3. Route demand ≤ `Q` for each route.
4. Depot demand ≤ `W_i` for each open depot.
5. Depot route count ≤ `V_i` for each open depot.

### 1.5 Objective

```
min  Σ_{i∈I} f_i y_i  +  g · |K|  +  Σ_{k∈K} dist(R_k)
```

where `dist(R_k) = Σ round(d_{a,b}, 1)` over consecutive pairs on the route, **with rounding applied pairwise before summation**. This rule is normative for COORDS instances. For FULL_MATRIX instances, distances are already fixed values in the file — sum them as-is with no further rounding.

---

## 2. File formats

Plain text, whitespace-delimited. Lines starting with `#` are comments and may appear anywhere — the parser and writer must preserve them in the header block and ignore them elsewhere. UTF-8, LF line endings.

### 2.1 Instance format

```
# seed=<int>
# generator_version=<semver>
# osm_extract=<iso8601 date>    ← only for FULL_MATRIX instances sourced from OSM
NAME : <instance_name>
CUSTOMERS : <n>
DEPOTS : <m>
VEHICLE_CAPACITY : <Q>
ROUTE_FIXED_COST : <g>
DISTANCE_FORMAT : COORDS | FULL_MATRIX
DEPOT_SECTION
<depot_id> <x> <y> <opening_cost> <capacity> <max_vehicles>
...
CUSTOMER_SECTION
<customer_id> <x> <y> <demand>
...
DISTANCE_SECTION                 ← only when DISTANCE_FORMAT = FULL_MATRIX
<full (m+n) x (m+n) matrix, row by row, whitespace-separated>
EOF
```

**Amendments from the original proposal PDF:**
- The `TYPE` field is **removed**. `DISTANCE_FORMAT` alone determines whether coordinates are the source of truth (COORDS) or a provided matrix is (FULL_MATRIX).
- `#` comment lines are now legal.
- `# seed=` and `# generator_version=` are **required** in every emitted instance.
- `# osm_extract=<YYYY-MM-DD>` is required when `DISTANCE_FORMAT = FULL_MATRIX`.

**Invariants enforced by the writer:**
- `depot_id` runs `1..m`, `customer_id` runs `m+1..m+n`.
- Matrix row/col order matches node index order (depots first, customers second).
- Coordinates are emitted with 6 decimal places (enough for lat/lon precision in projected meters).
- `f_i`, `g` emitted with 2 decimals. `q_j`, `W_i`, `V_i`, `Q` are integers.

### 2.2 Solution format

```
# instance=<instance_name>
# generator_version=<optional solver/team tag>
COST : <total_cost>
DEPOTS_OPENED : <k>
ROUTES : <total_routes>
DEPOT <depot_id>
ROUTE : <customer_id_1> <customer_id_2> ... <customer_id_last>
ROUTE : <customer_id_1> ...
DEPOT <depot_id>
ROUTE : ...
...
EOF
```

**Amendment from the original proposal:** `ROUTE <route_id>:` becomes `ROUTE :` — route IDs are dropped. The depot block groups routes; order within a depot is informational and has no semantic meaning. Routes are indexed globally by appearance order (for verifier error messages only).

- Depot is implicit at start and end of each route line.
- Each customer appears exactly once across all routes.
- `COST` must match the recomputed objective within tolerance `1e-4`.
- Empty routes (no customers) are **rejected** as infeasible.
- A depot appearing in the solution with zero routes is redundant but not rejected; the writer should omit empty DEPOT blocks.

---

## 3. Verifier

### 3.1 Deliverable

`smio_clrp_verify` — a standalone Python package with:

- Dependencies: **Python standard library only**. No numpy, scipy, pandas, pydantic, or heavier frameworks. The verifier runs on the competition platform on every submission and gets vendored by teams into their CI; keep the surface small.
- CLI: `smio-clrp verify <instance_file> <solution_file>` → exit code 0 on feasible, non-zero on infeasible, with a human-readable diagnostic.
- Library API: `verify(instance_path, solution_path) -> VerificationResult` where `VerificationResult` has `feasible: bool`, `reported_cost: float | None`, `recomputed_cost: float`, `errors: list[str]`.

### 3.2 Checks (in order)

1. Instance file parses; structural invariants hold.
2. Solution file parses.
3. Every customer `m+1..m+n` appears exactly once.
4. Every DEPOT block's `depot_id` is a valid depot index and (equivalently) is "open".
5. For each route: demand sum ≤ `Q`.
6. For each open depot: sum of demands of assigned customers ≤ `W_i`.
7. For each open depot: number of routes ≤ `V_i`.
8. Recomputed cost matches reported cost within `1e-4` absolute tolerance.

Failure at any check returns `feasible=False` and an error message identifying which check failed and the offending IDs.

### 3.3 Distance recomputation

- COORDS: each edge cost is `round(euclidean(a, b), 1)`. Route cost = Σ edge costs. **No further rounding at the route or total level.**
- FULL_MATRIX: edge cost is `matrix[a][b]` as read from the file, used verbatim.
- The verifier does **not** assume triangle inequality.

---

## 4. Instance design — the 30 official instances

### 4.1 Distribution

| Scale  | Count | n          | m      | Distance                        |
|--------|-------|------------|--------|---------------------------------|
| Small  | 10    | 200–500    | 10–20  | COORDS, unit box `[0, 1000]²`   |
| Medium | 10    | 600–1200   | 20–40  | COORDS, unit box `[0, 1000]²`   |
| Large  | 10    | 1500–3000  | 30–50  | FULL_MATRIX, ZMM road network   |

### 4.2 Capacity tightness (ρ targets)

Define:
- `ρ_depot = Σ q_j / Σ W_i`
- `ρ_vehicle = Σ q_j / (Σ V_i · Q)`

Targets per scale:
- Loose: both ρ ≤ 0.5
- Moderate: both ρ ∈ [0.65, 0.75]
- Tight: both ρ ≥ 0.85
- Asymmetric tight: one ρ ≥ 0.85, the other ≤ 0.5 (isolates which capacity binds)

**Guarantees per scale (10 instances):**
- At least 2 loose.
- At least 2 tight.
- At least 1 asymmetric-tight with depot capacity binding.
- At least 1 asymmetric-tight with vehicle capacity binding.
- At least 1 "pathological" instance: nearest-depot greedy assignment is provably suboptimal by > 5% under a carefully tuned `g` — forces teams to engage the location–routing interaction.
- Remaining slots: moderate tightness, spread across structural variations.

### 4.3 Structural variation axes

- **Customer spatial distribution**: uniform random; clustered (4–8 Gaussian clusters); mixed (50% clustered + 50% uniform).
- **Depot positioning**: random; grid; co-located with clusters; peripheral.
- **Demand distribution**: uniform `U(1, 20)`; bimodal (70% light `U(1, 5)` + 30% heavy `U(20, 50)`); proportional to cluster size (when customers are clustered).
- **g regime**: low (favors many short routes), medium, high (favors fewer long routes).

### 4.4 Design matrix

The concrete 30-instance design matrix is a YAML config in which each entry specifies `(scale, n, m, spatial, depots, demand, rho_depot, rho_vehicle, g_regime, seed)` and is the only source of truth for what the "official 2026 instances" are. **It is maintained privately by the organizers and is not distributed in this repo** — publishing it would publish the competition instances. For development, the repo ships `configs/mock-2026.yaml`: a representative mock set with the same shape and structural variety, but disjoint seeds and different sizes, so nothing in it reveals an official instance.

---

## 5. Generator design

### 5.1 Geographic split

- **Small and medium** are synthetic. Coordinates sampled in `[0, 1000]²`. Euclidean distances only. No geography, no OSM.
- **Large** instances use the Zona Metropolitana de Monterrey (ZMM) road network. Point sampling is geographic; distances come from OSRM-routed real road distances (FULL_MATRIX).

Rationale: road-network realism only pays off when it meaningfully differs from Euclidean, which requires scale and the asymmetry-from-mountains character of ZMM. Small/medium with synthetic ZMM geography would be aesthetic, not algorithmic.

### 5.2 ZMM sampling (large instances)

**Bounding region:** the 12 municipios of ZMM plus Santiago and Salinas Victoria:
Monterrey, San Pedro Garza García, San Nicolás de los Garza, Guadalupe, Apodaca, General Escobedo, Santa Catarina, García, Juárez, Cadereyta Jiménez, Salinas Victoria, Santiago, Pesquería, General Zuazua.

**Customer placement:**
- Sample points uniformly from OSM polygons tagged `landuse=residential` or `landuse=commercial`, weighted by polygon area.
- Produces realistic density: dense in Centro / San Nicolás / mid-Monterrey, sparse in Cadereyta / García periphery.
- **Do not** use retail POIs (e.g. OXXO stores) — overspecific to one chain and invites the wrong narrative.

**Depot placement:**
- Sample from polygons tagged `landuse=industrial`.
- Matches real warehouse siting along the Apodaca/Escobedo industrial corridor, Guadalupe, García.

**Distances:**
- Self-hosted OSRM container with Geofabrik Nuevo León extract.
- Matrix endpoint produces full `(m+n) × (m+n)` road distances in meters.
- Converted to floating-point meters, rounded to 1 decimal at emission time.
- Expect mild asymmetry (one-way streets, highway on/off ramps) — this is the signal we want.
- Expect occasional triangle-inequality violations at extract boundaries; verifier does not assume TI.

### 5.3 OSRM integration

The generator has an `OSRMClient` interface with two implementations:

- `OSRMContainer` — talks to a local OSRM HTTP server. Default in production.
- `OSRMFixture` — loads pre-canned small responses from `tests/fixtures/osrm/`. Default in tests.

The `docker run` incantation for the OSRM container lives in `README.md` under "Producing large-scale instances" — it is not a runtime dependency of the generator itself; the matrices are baked into the emitted instance files. Claude Code can develop against `OSRMFixture` end-to-end without Docker.

### 5.4 Feasibility and triviality screen

Every candidate instance passes through a screen before being accepted:

1. **Feasibility**: run a constructive heuristic — nearest-depot customer assignment, then First-Fit Decreasing bin-packing of customers into routes within `Q` and `V_i`. If it fails to place every customer, resample.
2. **Non-triviality**: if the screen's solution is the trivial-case answer (one depot, one route per customer, etc.), or if a naive clustering solves it to within 1% of the constructive bound in under 100ms, resample with tightened parameters.
3. The screen is **not** a solver and its output is not published. It exists solely to reject degenerate instances.

### 5.5 Reproducibility

- Every instance is fully determined by `(design_matrix_entry, seed, generator_version, osm_extract_hash)` where the last is only relevant for large instances.
- The generator CLI accepts `--config <design-matrix>.yaml --seed-base <int>` and emits every instance in that config deterministically.
- `generator_version` follows semver. Breaking changes to sampling or distance computation bump major.

---

## 6. Repo layout

```
smio-clrp/
├── pyproject.toml             # two packages: smio_clrp, smio_clrp_verify
├── README.md                  # OSRM setup, CLI usage, contributor notes
├── SPEC.md                    # this file
├── RATIONALE.md               # design rationale (the "why")
├── LICENSE                    # MIT (code)
├── NOTICE                     # OSM/ODbL attribution for FULL_MATRIX instances
├── src/
│   ├── smio_clrp/
│   │   ├── __init__.py
│   │   ├── instance.py        # @dataclass Instance, Depot, Customer
│   │   ├── io.py              # read/write the CLRP format
│   │   ├── generator.py       # top-level generate() API
│   │   ├── spatial.py         # synthetic placement strategies
│   │   ├── zmm.py             # ZMM polygon sampling
│   │   ├── demands.py         # demand distributions
│   │   ├── capacities.py      # ρ-targeted capacity sampling
│   │   ├── distances.py       # Euclidean + OSRM adapters
│   │   ├── osrm.py            # OSRMClient interface, Container + Fixture impls
│   │   ├── screen.py          # feasibility + triviality screen
│   │   └── cli.py             # `smio-clrp generate ...`
│   └── smio_clrp_verify/
│       ├── __init__.py
│       ├── verify.py          # stdlib-only verifier
│       └── cli.py             # `smio-clrp verify <inst> <sol>`
├── configs/
│   ├── mock-2026.yaml         # public mock instance set (COORDS)
│   └── sample.yaml            # small config for smoke tests
├── instances/
│   ├── mock/                  # shipped: COORDS mock instances
│   └── sample/                # one small instance + feasible solution
├── tests/
│   ├── fixtures/
│   │   └── osrm/              # canned OSRM responses for deterministic tests
│   ├── test_io_roundtrip.py   # emit → parse → re-emit byte-equal
│   ├── test_verify.py         # feasible and infeasible cases
│   ├── test_generator.py      # sample config produces valid instances
│   └── test_screen.py
└── .github/workflows/ci.yml   # pytest + ruff + mypy
```

### 6.1 Package boundaries

- `smio_clrp_verify` depends only on the **Python standard library**. This is a hard rule — no numpy, scipy, pandas, pydantic, or other frameworks. Teams will embed the verifier in their own tooling; keep the surface small.
- `smio_clrp` may depend on numpy, scipy, shapely, pyproj, httpx, click, pyyaml. It may **not** import from `smio_clrp_verify`, but it may import the verifier's parser if a shared parser is extracted into a third package `smio_clrp_format` (optional — don't do this prematurely).

### 6.2 Tooling

- Python 3.11+.
- `ruff` for lint and format (`line-length = 100`, enable `E, F, I, UP, B, SIM, RUF`).
- `mypy --strict` on `smio_clrp_verify`; `mypy` (non-strict) on `smio_clrp`.
- `pytest` with `pytest-cov`; minimum 85% coverage on `smio_clrp_verify`.
- CI on GitHub Actions: lint, typecheck, test on Python 3.11 and 3.12.

### 6.3 Licensing

- Code: MIT.
- Instance files derived from OSM: ODbL share-alike (required by OSM). `NOTICE` file carries attribution: "Contains data from © OpenStreetMap contributors, licensed under ODbL". Generator emits this as a `# license=ODbL` comment line in FULL_MATRIX instances.
- Synthetic instances: CC0.

---

## 7. Build order

Each step ends with a working, tested, committable state.

1. **Scaffold** — `pyproject.toml`, src layout, ruff + mypy config, CI skeleton, empty packages.
2. **Format layer** — `instance.py` (dataclasses), `io.py` (read/write), round-trip tests. Include one hand-written fixture instance and one hand-written fixture solution.
3. **Verifier** — `smio_clrp_verify` complete with CLI, stdlib only, tests for every failure mode in §3.2. This milestone produces something publishable on its own.
4. **Synthetic generator** — `spatial.py`, `demands.py`, `capacities.py`, `distances.py` (Euclidean only), `generator.py` for COORDS instances. Emit 3–5 small/medium instances from `configs/sample.yaml`. All pass the verifier (against a trivial reference solution).
5. **Feasibility/triviality screen** — `screen.py`, integrated into the generator pipeline.
6. **OSRM adapter** — `osrm.py` with `OSRMClient` interface, `OSRMFixture` for tests, `OSRMContainer` for production. Fixture-based tests pass without Docker. `README.md` documents the `docker run` steps for the real container.
7. **ZMM sampling** — `zmm.py`, OSM polygon loading, weighted area sampling. Integration test with fixture OSRM produces a small FULL_MATRIX instance.
8. **Design matrix** — the private official design matrix, hand-tuned to meet the §4.2 guarantees, plus the public `configs/mock-2026.yaml`. Generator CLI can emit every entry in a config (small/medium immediately; large requires a real OSRM container).
9. **Polish** — README, end-to-end docs, contributor guide, example solutions.

Each milestone surfaces to the user before proceeding to the next.

---

## 8. Out of scope (for this repo)

- Competition web platform, registration, submission endpoint.
- Leaderboard and scoring implementation (the `St = Σ Δ_{ℓ,t} + B Σ b_{ℓ,t}` logic).
- Hexaly baseline production (Hexaly runs their own solver; we receive `.sol` files and archive them).
- Tie-breaking and time-granularity rules for the lead-time scoring — these live in the rules document, not in this spec.

---

*The design rationale behind the choices in this spec lives in `RATIONALE.md` at the repo root.*
