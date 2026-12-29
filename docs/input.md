# Inputs for `mf_gpu`

Supply `--top system.top --gro state.gro --out run`. The output directory must be
new or empty. Expose exactly one CUDA device to the process. The executable
reads a subset of GROMACS text formats. Set simulation options on the command
line. It does not read MDP, TPR or CPT files.

## Topology

Use lowercase section names and one record per line. A semicolon starts a
comment. Relative `#include "file.itp"` paths resolve from the including file,
with up to 12 nested includes. The reader treats **all macros as undefined**
in `#ifdef` and `#ifndef` blocks. It accepts `#else` and `#endif`. Resolve any
required defines or other preprocessing before loading the topology.

| Global section | Required content |
| --- | --- |
| `[ defaults ]` | Exactly one row, `1 2` |
| `[ atomtypes ]` | Six fields, `name mass charge A sigma epsilon`. Declare all types before the pair table. |
| `[ nonbond_params ]` | `type_i type_j 1 sigma epsilon`, with positive sigma (nm) and nonnegative epsilon (kJ/mol) |
| `[ moleculetype ]` | `name nrexcl`, where `nrexcl` is 0 or 1, followed by the molecule sections below |
| `[ molecules ]` | `name count` with positive integer counts in GRO order |

The reader builds a symmetric matrix from explicit pairs. Supply each unordered
pair of **used** types, including every self pair. There is no mixing rule or
fallback to atom-type LJ values. The optional `[ system ]` title is ignored.

Within each molecule, number particles consecutively from 1. Provide parameters
inline. Use nm, ps, kJ/mol, degrees for input angles, and atomic mass units.

| Molecule section | Accepted record |
| --- | --- |
| `[ atoms ]` | `id type resnr residue atom cgnr charge [mass]`. Charge comes from this row. Omit mass to inherit the type mass. |
| `[ bonds ]` | `i j 1 length k` for a harmonic bond |
| `[ constraints ]` | `i j 1 length` between distinct, positive-mass beads |
| `[ angles ]` | `i j k function theta0 K`, function 2 (cosine) or 10 (restricted bending) |
| `[ dihedrals ]` | `i j k l 1 phase K multiplicity` with positive integer multiplicity, or `i j k l 2 phase K` for a harmonic improper |
| `[ exclusions ]` | `i j [k ...]` excludes each listed partner of `i` |
| `[ virtual_sitesn ]` | `site 2 a b c d` for a zero-mass site at the center of mass of four positive-mass parents |

With `nrexcl = 1`, bonds and constraints also generate exclusions. Define each
zero-mass site exactly once and supply its exclusions explicitly. Additional
terms such as `[ pairs ]`, restraints and other virtual-site functions are unsupported.

The GPU requires integer charges in elementary charge units and allows up to
64 particles per connected constraint component. The size checks cap the
system at 1,000,000 particles and 65,535 used types. Memory, local cell
occupancy and neighbor row capacity can impose lower limits.

For grouped water kernels, keep neutral, positive-mass beads of type `W` in a
single contiguous block. They must have no bonded interactions, constraints,
exclusions or virtual-site dependencies. Check `grouped_waters` in `summary.json`.

## Coordinates and velocities

The GRO count, order and atom names must match the expanded topology, including
virtual sites. Use fixed-width records with a 20-character label prefix.
The first two coordinate decimal points determine the width (8 to 30 characters).
Use the same field width throughout. Coordinates are in nm.

For `--steps` greater than zero, provide velocities in nm/ps on every row.
Leapfrog uses velocities at `t - dt/2`. Start with equilibrated coordinates
and nonzero kinetic energy in each thermostatted group. Use an orthorhombic
periodic box with all three lengths greater than 2.2 nm. The box line accepts
three lengths, optionally followed by six zeros.

## Temperature groups

Omit `--ndx` for a single `System` group. With an NDX file the selection is fixed.

- If either `[ W_ION ]` or `[ POPC ]` appears, provide **all three** groups
  `[ Protein ]`, `[ W_ION ]` and `[ POPC ]`.
- Otherwise provide `[ Protein ]` and `[ non-Protein ]`.

Names are case insensitive and ignore whitespace. Other groups are ignored.
The selected groups must cover every global 1-based index exactly once and
each must have positive degrees of freedom. Keep every constrained pair together
and each virtual site with all its parents, including when checking a single frame.

## Simulation settings

The time step is fixed at 20 fs. Potential-shifted LJ and reaction-field
electrostatics use a 1.1 nm cutoff, relative permittivity 15 and infinite
external permittivity. No PME or triclinic box mode is available.

- `--steps 0` is the default single-frame audit. For dynamics, `--warmup`
  counts toward the requested steps and must be smaller than the total.
- The default is semi-isotropic NPT with Parrinello–Rahman (12 ps, every
  2 steps). `--barostat c-rescale` requires NPT and defaults to 4 ps every
  5 steps. Specify `--tau-p` and `--pc-period` to match your protocol.
  The pressure target is 1 bar and the compressibility is 0.0003 per bar.
- NVT and NPT use independent V-rescale draws by default at 310 K with
  `--tau-t 1 --tc-period 10`. Reserve `--tc-noise shared` for diagnostics.
- Linear momentum removal defaults to every 100 steps in NVT/NPT and is
  disabled in NVE. `--log-every` defaults to 100. XTC output is off by default.

Check `summary.json` for the settings actually used. Run a short
`--audit-every 1` check before timing a new topology. The GPU's `final.gro`
contains coordinates, half-step velocities and the box. It lacks the random
streams and coupling history required for an exact continuation.
