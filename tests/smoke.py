"""Check the CPU executable against analytic results for examples/toy."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


TOY = Path(__file__).resolve().parents[1] / "examples" / "toy"
RC = 1.1  # nm
K = 138.935457644382 / 15  # kJ nm mol^-1 e^-2 in the dielectric medium


def run(executable, output, steps):
    subprocess.run([executable, "--top", str(TOY / "system.top"),
                    "--gro", str(TOY / "start.gro"), "--out", str(output),
                    "--ensemble", "nve", "--steps", str(steps),
                    "--precision", "fp64"], check=True)
    with (output / "frame.tsv").open() as stream:
        frame = list(csv.DictReader(stream, delimiter="\t"))
    return json.loads((output / "summary.json").read_text()), frame


def check(name, actual, expected):
    if not math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError(f"{name}: got {actual}, expected {expected}")


def lj(r, sigma, epsilon):
    """Shifted potential and radial force, positive for repulsion."""
    x = (sigma / r) ** 6
    y = (sigma / RC) ** 6
    return 4 * epsilon * (x*x - x - y*y + y), 24 * epsilon * x * (2*x - 1) / r


def check_frame(summary, frame):
    check("atoms", len(frame), 7)
    check("active pairs", summary["pairs"], 3)
    check("exclusions", summary["exclusions"], 1)
    check("constraints", summary["constraints"], 1)
    # Dimer, free charges, mixed pair, and W pair across the periodic face.
    d, r, s, w = 0.4, 0.8, 0.9, 0.625
    qq, fq = lj(r, 0.43, 1.7)
    qw, fm = lj(s, 0.46, 1.3)
    ww, fw = lj(w, 0.41, 2.3)
    # Self energies cancel both RF constants. The excluded dimer retains
    # the quadratic RF correction but has no direct Coulomb or LJ term.
    rf = -K * (1/r + (d*d + r*r) / (2 * RC**3))
    energy = summary["energies_kj_mol"]
    check("LJ energy", energy["lj"], qq + qw + ww)
    check("RF energy", energy["rf"], rf)
    check("potential energy", energy["potential"], qq + qw + ww + rf)
    fd = K * d / RC**3
    fq -= K * (1/r**2 - r / RC**3)
    forces = [(-fd, 0, 0), (fd, 0, 0), (0, -fm, -fq), (0, 0, fq),
              (fw, 0, 0), (-fw, 0, 0), (0, fm, 0)]
    for i, (row, force) in enumerate(zip(frame, forces), start=1):
        for key, value in zip(("fx", "fy", "fz"), force):
            check(f"bead {i} {key}", row[key], value)
    virial = [d*fd + w*fw, 0, 0, 0, s*fm, 0, 0, 0, r*fq]
    for i, value in enumerate(virial):
        check(f"virial {i}", summary["force_virial_kj_mol"][i], value)


def main(executable):
    with tempfile.TemporaryDirectory() as tmp:
        check_frame(*run(executable, Path(tmp) / "initial", 0))
        summary, frame = run(executable, Path(tmp) / "nve", 21)
        check("completed steps", summary["end_step"], 21)
        check("timestep", summary["dt_ps"], 0.02)
        separation = [float(frame[1][k]) - float(frame[0][k]) for k in "xyz"]
        check("projected distance", math.sqrt(sum(x*x for x in separation)), 0.4)
        if abs(separation[1]) < 0.01:
            raise AssertionError("expected dimer rotation during NVE")


if __name__ == "__main__":
    main(sys.argv[1])
