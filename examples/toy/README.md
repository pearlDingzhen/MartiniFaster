# Seven-bead smoke test

This toy system uses invented parameters and half-step velocities. Use it
to check a build. It has no physical interpretation as a Martini model.

The initial configuration in a 6 nm periodic cube has three active pairs.

| Beads | Distance (nm) | Interaction |
| --- | ---: | --- |
| 3 and 4 | 0.800 | Opposite charges with Lennard-Jones and reaction field |
| 3 and 7 | 0.900 | Mixed Q–W Lennard-Jones |
| 5 and 6 | 0.625 | W–W Lennard-Jones across the periodic boundary |

Beads 1 and 2 form a rotating, constrained dipole. Their 0.400 nm
constraint excludes the direct interaction while retaining the reaction
field correction. Beads 4 and 7 are just outside the 1.1 nm cutoff.

From the repository root, use a fresh output directory for each command.
The CPU reference should report three pairs and an initial potential of
approximately −15.210918 kJ/mol.

```sh
build/martinifaster --top examples/toy/system.top --gro examples/toy/start.gro \
  --ensemble nve --steps 0 --out toy-frame
python3 tests/smoke.py build/martinifaster
```

The Python test compares initial energies, forces and virial to analytic
values and checks the dimer after 21 steps. It needs only the standard
library. To run a separate CUDA audit, expose one available GPU to the
process and inspect `toy-gpu/audit.tsv` after this short run.

```sh
build/mf_gpu --top examples/toy/system.top --gro examples/toy/start.gro \
  --kernel standard --ensemble nve --steps 21 --warmup 0 \
  --audit-every 10 --log-every 10 --out toy-gpu
```

This input exercises the standard CUDA backend. It is too small to trigger
the Spark mixed-system path or provide meaningful throughput measurements.
