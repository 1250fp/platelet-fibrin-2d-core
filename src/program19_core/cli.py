"""Run one corrected stack at a condition from the paper."""
import argparse
from .mechanical_runner import DESIGN, TRACTIONS, run_stack


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--m", type=int, choices=DESIGN, default=8, help="slabs per stack (default: 8)")
    p.add_argument("--rep", type=int, default=1, help="replica number (default: 1)")
    p.add_argument("--f0", type=float, choices=TRACTIONS, default=2.233, help="traction in nN (default: 2.233)")
    p.add_argument("--out", default="runs_corrected", help="parent output folder")
    args = p.parse_args(argv)
    try:
        folder = run_stack(args.m, args.rep, args.f0, args.out)
    except ValueError as exc:
        p.error(str(exc))
    print(f"Complete: {folder}")
    return 0
