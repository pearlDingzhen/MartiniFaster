"""Check CPU continuation across thermostat and barostat events."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

TOY = Path(__file__).resolve().parents[1] / "examples" / "toy"


def run(exe, out, ensemble, steps, previous=None):
    gro = previous / "final.gro" if previous else TOY / "start.gro"
    args = [exe, "--top", TOY / "system.top", "--gro", gro, "--out", out,
            "--ensemble", ensemble, "--steps", str(steps), "--seed", "1507",
            "--tc-period", "20", "--log-every", "7"]
    if ensemble == "npt":
        args += ["--barostat", "c-rescale", "--pc-period", "20", "--tau-p", "40"]
    if previous:
        args += ["--resume", previous / "coupling.state"]
    subprocess.run(args, check=True)
    summary = json.loads((out / "summary.json").read_text())
    with (out / "frame.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 7:
        raise AssertionError("expected all seven beads")
    state = [float(row[key]) for row in rows for key in ("x", "y", "z", "vx", "vy", "vz")]
    return summary["end_step"], state + summary["box_nm"]


def check(exe, root, ensemble):
    # Split after a barostat event, just before a thermostat event.
    _, full = run(exe, root / "full", ensemble, 43)
    run(exe, root / "first", ensemble, 21)
    end, resumed = run(exe, root / "second", ensemble, 22, root / "first")
    if end != 43 or not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
                            for a, b in zip(full, resumed)):
        raise AssertionError(f"{ensemble} CPU continuation differs from the continuous run")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("nvt", "npt"):
            check(sys.argv[1], Path(tmp) / mode, mode)
