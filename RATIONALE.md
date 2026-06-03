# Design rationale

This document explains *what* the `smio-clrp` generator and verifier do and
*why* they are built the way they are. It is a companion to
[`SPEC.md`](SPEC.md), which is the authoritative reference for the problem,
the file formats, and the verifier semantics. Read this for the intuition;
read `SPEC.md` for the exact rules.

It is written for challenge participants and contributors. It deliberately
stops short of describing the exact parameters, seeds, or constructions of
the official competition instances — those are held privately so the
competition stays fair. What it does cover is the *philosophy*: enough to
understand and trust the instances you will be solving.

## Two tools, one problem

The repo ships two installable packages with a hard boundary between them:

- **`smio_clrp`** — the instance generator. It samples synthetic instances
  and assembles real-road-network instances. It can pull in numeric and
  geospatial libraries because it only ever runs on the organizers' machines.
- **`smio_clrp_verify`** — the solution verifier. It is **standard library
  only**, by design. The verifier runs on the competition platform on every
  submission, and participants are encouraged to vendor it into their own CI
  to check solutions locally. A small, dependency-free surface is what makes
  that safe and easy. The verifier never imports from the generator.

The problem itself is the **Capacitated Location Routing Problem (CLRP)**:
decide which depots to open, assign each customer to an open depot, and
design vehicle routes — all at once, minimizing the sum of depot opening
costs, a fixed cost per dispatched route, and total travel distance, subject
to vehicle capacity, depot capacity, and per-depot vehicle-count limits. The
interesting part is that the location decision and the routing decision are
coupled: the cheapest set of depots to open depends on the routes they
induce, and vice versa.

## Why instances vary the way they do

A benchmark made of one kind of instance rewards one kind of solver. The
challenge instead spans several **axes of variation** so that no single
algorithmic trick dominates, mirroring the structure described in
[`SPEC.md`](SPEC.md) §4:

- **Scale.** Small and medium instances are synthetic; large instances use a
  real metropolitan road network (see below). Bigger instances stress
  scalability; smaller ones can be reasoned about more tightly.
- **Capacity tightness.** Each instance has a target *demand-to-capacity*
  ratio, both for depot capacity and for the vehicle fleet. Loose instances
  leave slack; tight instances force nearly every unit of capacity to be
  used. Some instances are deliberately *asymmetric* — tight on depot
  capacity but loose on vehicles, or vice versa — to isolate which
  constraint actually binds.
- **Spatial structure.** Customers may be spread uniformly, gathered into a
  handful of clusters, or a mix of both. Depots may be placed at random, on a
  grid, on the periphery, or co-located with customer clusters.
- **Demand structure.** Demands may be uniform, bimodal (many small orders
  plus a few large ones), or scaled to cluster size.
- **Route-cost regime.** The fixed cost charged per dispatched route is tuned
  per instance: a low cost favors many short routes, a high cost favors fewer
  long ones.

A few instances are tuned so that the obvious greedy approach — assign every
customer to its nearest depot, then route — is **measurably worse than the
optimum**. The point is to reward solvers that genuinely engage the joint
location-and-routing decision rather than treating the two halves
separately. We document that such instances *exist* and what property they
have; we do not publish how they are constructed.

## Synthetic vs. real-road distances

Small and medium instances live in a plain `[0, 1000]²` square with
**Euclidean** distances. They carry no geography on purpose: synthetic
geometry is reproducible anywhere, with no external data, and is plenty to
exercise the algorithmic core.

Large instances use the **Monterrey metropolitan road network** and real
driving distances between points, stored as a full distance matrix. Real
roads matter at scale because they differ from straight-line distance in ways
that change the answer: one-way streets and highway ramps make the matrix
mildly **asymmetric**, and detours around terrain occasionally violate the
triangle inequality. The verifier therefore never assumes symmetry or the
triangle inequality. Road distances come from a self-hosted routing engine
rather than a commercial API, for three reasons: cost (a full matrix for a
large instance is millions of entries), rate limits, and — most importantly
— reproducibility, since pinning the map snapshot lets anyone regenerate the
same matrix. The README documents that pipeline end to end.

## Determinism

Given the same configuration, seed, and generator version, the generator
produces **bit-identical** output. Sampling happens in a fixed order, output
iteration is ordered, and no wall-clock time enters any seed. This is what
lets the organizers regenerate the exact official instances on demand and
lets anyone audit that a published instance really came from its stated
inputs. Any change to the sampling that would alter output for a fixed seed
is treated as a version-bumping breaking change.

## Why generated instances are screened

Before any instance is accepted, it passes a **feasibility and
non-triviality screen**. A deliberately simple constructive heuristic
(nearest-depot assignment followed by first-fit bin-packing into routes)
must be able to place every customer within the capacity limits; if it
cannot, the candidate is rejected. The screen also rejects instances that
degenerate into a trivial problem.

The screen is **not a solver**, and its output is never published as a
solution. Its only job is to keep degenerate or accidentally-infeasible
instances out of the released set. An instance surviving the screen is a
guarantee that *a* feasible solution exists — not a hint about what a *good*
one looks like.

## The pairwise-rounding rule

For Euclidean instances, each edge distance is rounded to one decimal place
*before* it is added into a route's length — never the other way around.
This one rule, stated normatively in [`SPEC.md`](SPEC.md) §1.5, is the most
common source of tiny cost mismatches between a team's solver and the
verifier. The verifier recomputes every cost from scratch under this rule and
checks it against the reported cost within a small absolute tolerance. For
real-road instances the matrix values are already fixed and are summed
verbatim.

## The mock instances in this repo

The official competition instances are maintained privately by the
organizers. To let teams develop and tune against something representative,
this repo ships a **mock set** (`configs/mock-2026.yaml`) that mirrors the
structural variety above — loose, moderate, tight, and asymmetric regimes,
plus several spatial and demand structures — using seeds in a disjoint range
and different sizes. The mocks are real, screened, verifiable instances; they
are simply not the ones you will be scored on. Use them to shake out your
solver, your I/O, and your verifier integration before the official release.
