# CUDA paths and validation

The CPU reference and the CUDA engine share a topology parser, model and
force-field conventions in [src/core](../src/core/). The CUDA
[entry point](../src/cuda/gpu_main.cpp) selects one implementation per run.
Each implementation owns its data layout and kernel scheduling in
`src/cuda/<path>/resident.cu`. Shared kernel fragments live in
[src/cuda/shared](../src/cuda/shared/).

## How to identify the path

Start with `--kernel auto --spark auto --shake-path auto` (the defaults).
Read all three output fields in `summary.json`. The historical `dawn-` prefix
in `kernel` names the scheduling family. Two specialized implementations
retain the `dawn-overlap` family name.

| Path | Output fields | Intended use |
| --- | --- | --- |
| [cell](../src/cuda/cell/) | `kernel=dawn-cell` | Small unconstrained systems whose grid fits the device |
| [small](../src/cuda/small/) | `kernel=dawn-small` | Small systems without constraints or virtual sites |
| [clone](../src/cuda/clone/) | `kernel=dawn-clone` | Coincident sites represented by four equal contributions from a single parent |
| [standard](../src/cuda/standard/) | `kernel=dawn-standard` | General fallback within the supported subset |
| [overlap](../src/cuda/overlap/) | `kernel=dawn-overlap`, `shake_path=dawn`, `spark_path=off` | Overlap late nonbonded work with constraint solving |
| [short](../src/cuda/short/) | `shake_path=short` | Small constraint networks in water-rich systems |
| [spark](../src/cuda/spark/) | `spark_path=gexact_clean` | Mixed systems with a compact active interaction matrix |

Spark requires the overlap family, at least 8,192 particles, a neutral W
fraction from 10% through 90%, at most 32 active types and two lanes per
regular row. The short-network solver has priority when eligible.
The latter tests connected component sizes and edge coloring as well as
water fraction and particle count. Forcing a path can violate its assumptions.
Use `--spark off` or `--shake-path dawn` for paired comparisons. An explicit
`--relist` disables automatic selection of the two small-system paths.

## What Spark computes

The [water kernel](../src/cuda/spark/gpu_water.cuh) groups up to four
spatially nearby water centers. It builds one candidate row using the
union of their buffered search regions. A warp loads a candidate position
and a pair of water interaction coefficients for all four centers. Each
center excludes itself by spatial slot and evaluates its own distance
using current coordinates. Only pairs inside the physical cutoff contribute.
Water eligibility is checked independently of the path name. Inspect
`grouped_waters` to see how many beads were grouped.

The [pair kernel](../src/cuda/spark/gpu_pairs.cuh) can address two five-bit
type IDs directly in the interaction matrix. Coefficients come from the
explicit topology. Distinct bead types may share coefficients. The kernel
still treats their topology, charges and exclusions separately.

The GPU uses a periodic 32-bit coordinate grid for pair displacements,
single-precision pair arithmetic and higher precision in selected updates
and reductions. Expect rounding differences relative to the CPU FP64 path.
Run comparisons on matched frames. Independent trajectories will diverge.

## Read a check run

- `--steps 0` checks one frame. For a short trajectory, `--audit-every N`
  requests synchronized comparisons and a final frame check. These runs
  omit throughput fields. A CPU reference evaluates the current GPU
  coordinates with a fresh list.
- `audit.tsv` reports potential energy differences in kJ/mol, the relative
  L2 force error, maximum force component error and maximum diagonal virial
  error. Inspect `changed_pairs` alongside `max_distance_from_cutoff_nm`.
  A pair can cross the cutoff under rounding. A count difference of zero
  alone cannot establish that the active pair sets agree.
- SHAKE checks the relative squared-length residual before pressure scaling.
  C-rescale then dilates the coordinates with the box. The final relative
  length error can exceed the solver tolerance on a scaling step. The next
  step projects the constraints again. Compare frames at the same phase
  of the pressure schedule.
- `energy.tsv` samples the trajectory from step zero for positive step counts.
  The final configuration is in `final.gro`. Optional `traj.xtc` stores
  coordinates at the requested interval.
- For timing, turn auditing off and keep the warmup, seed, coupling groups,
  temperature and pressure schedules, output intervals and GPU environment
  fixed across runs. Inspect `loop_seconds`, `graph_steps`, `list_builds`,
  `recoveries` and `discarded`. Loop timing excludes setup and final file
  serialization. Compare repeated measurements on an idle GPU.

The [toy case](../examples/toy/) provides a separate analytic check on
the CPU force conventions. A GPU audit shares the model reader and some
math with the engine. For scientific use also check independent reference
energies, energy drift, density and ensemble fluctuations. For membrane
systems, allow for slow area relaxation and check sensitivity to the pressure
coupling interval and time constant.

The CPU executable supports continuation from `final.gro` and
`coupling.state` together. The [continuation test](../tests/continuation.py)
compares split and continuous CPU runs across NVT and NPT coupling events.
The GPU executable has a separate state layout and runs a single segment.
