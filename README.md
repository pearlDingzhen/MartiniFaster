# MartiniFaster

MartiniFaster is a single-GPU molecular dynamics engine for the
[Martini 3](https://cgmartini.nl/) coarse-grained force field. It reads explicit
pair parameters from the topology. Native CUDA kernels share neighbor searches
across nearby water beads, specialize Lennard-Jones lookups for small type
matrices, and overlap nonbonded work with constraint solving.

**Research preview · Spark**. This snapshot targets Linux and the NVIDIA RTX 4090.
It includes a CPU reference, a CUDA engine and a self-contained test system.
Use it for short simulations, force checks and performance experiments. Validate
each new system before drawing physical conclusions.

## Build

Use a C++17 compiler, CMake 3.18 or newer and the NVIDIA CUDA toolkit. The
reference build uses GCC 11.4, CUDA 12.8 and compute capability 8.9. Python
3.8 or newer enables the analytic test. It needs no third-party packages.

```sh
git clone https://github.com/pearlDingzhen/MartiniFaster.git
cd MartiniFaster
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j2
(cd build && ctest --output-on-failure)
```

- **CPU only**. Configure with `-DMF_ENABLE_CUDA=OFF`. The CPU reference executable is `build/martinifaster`.
- **XTC trajectories**. Install libxdrfile separately and add `-DMF_ENABLE_XTC=ON` to the CUDA configuration. If needed, set `XDRFILE_INCLUDE_DIR` to the directory containing `xdrfile_xtc.h` and `XDRFILE_LIBRARY` to the library file. Request output with `--xtc-period N`.
- **Other GPUs**. Change `CMAKE_CUDA_ARCHITECTURES` to match the device. Performance and numerical behavior on other architectures still need validation.

## Check your build

The default tests run without a GPU. The [seven-bead example](examples/toy/)
uses synthetic parameters to test energies, forces, the virial, periodic images
and a rotating constraint. The initial CPU potential should be about
−15.210918 kJ/mol.

```sh
build/martinifaster --top examples/toy/system.top --gro examples/toy/start.gro \
  --steps 0 --out runs/toy-cpu
```

Expose **one** available GPU to the process, for example through
`CUDA_VISIBLE_DEVICES`. Use a new output directory for each run.

```sh
build/mf_gpu --top examples/toy/system.top --gro examples/toy/start.gro \
  --kernel standard --ensemble nve --steps 21 --warmup 0 \
  --audit-every 10 --log-every 10 --out runs/toy-gpu
```

Inspect `runs/toy-gpu/audit.tsv` for differences against the FP64 CPU evaluator
on the same frames. The toy input exercises the standard kernel. See
[CUDA paths and validation](docs/engine.md) for the larger-system paths.

## Run your own system

Read the [input requirements](docs/input.md) first. Supply a compatible GROMACS
text topology, its included parameter files, and an equilibrated orthorhombic
GRO with half-step velocities. Martini force-field files and research systems
are distributed separately by their respective owners.

This example checks a membrane system with one temperature group, V-rescale
and semi-isotropic C-rescale. Both coupling periods are 20 steps. The 40 ps
barostat time constant is an example setting. Test the pressure response and
fluctuations for your system. For multiple temperature groups add a compatible
`--ndx system.ndx`.

```sh
build/mf_gpu --top system.top --gro state.gro --out runs/check \
  --ensemble npt --temperature 310 --tc-period 20 --tau-t 1 \
  --barostat c-rescale --pc-type semiisotropic --pc-period 20 --tau-p 40 \
  --com-period 100 --steps 101 --audit-every 21 --log-every 100
```

For timing, replace `--steps 101 --audit-every 21` with
`--steps 100000 --warmup 20000` and choose another output directory.
The warmup is included in the total. Check the selected kernels and measured
`ns_day` in `summary.json`. Divide by 1000 for μs/day.
Run `build/mf_gpu --help` for all options.

## Scope and limitations

- The model uses a fixed 20 fs leapfrog step, potential-shifted Lennard-Jones interactions and reaction-field electrostatics at 1.1 nm. The supported topology subset includes SHAKE constraints and four-parent centers of mass.
- Automatic kernel selection uses topology and device rules. It performs no timed search. The small example cannot predict the throughput of a membrane simulation.
- The GPU executable runs one segment with 32-bit step counters. Buffer use grows with the step count. Thermostat draw storage alone uses 48 bytes per requested step. The final GRO lacks the random and coupling state required for an exact restart.
- A short force audit cannot establish long-term NVE stability, NPT fluctuations or transport properties. Check these separately for the intended protocol.

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) · `LicenseRef-MITNC-1.0`.
The license permits commercial use subject to its terms. Section 2 excludes
Anthropic and other defined parties. These restrictions make this a
source-available project outside the [Open Source Definition](https://opensource.org/osd).

[Upstream license](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE)
