"""Run the analysis scripts of the repository in order, from the day tables to the figures.

Usage: python analysis/run_all.py [--list] [--from N] [--only N [N ...]]
Default: steps 00 to 10. --list prints the steps and runs nothing; --from N starts at step N; --only runs the
named steps. Each step runs as its own process from the folder of the repository; the run stops at the
first step that exits with a non-zero code.
"""
import argparse
import subprocess
import sys
import time

from cgm_reliability.paths import ROOT

# (number, file, purpose, approximate minutes on a 12-thread CPU, writes a local file)
STEPS = [
    ("00", "analysis/00_build_day_tables.py", "build the day-level tables", 0.2, False),
    ("01", "analysis/01_cohort_table.py", "analysed CGMacros people by HbA1c group", 0.1, False),
    ("02", "analysis/02_missingness.py",
     "share of 24-hour blocks that fail the 90% coverage rule", 0.1, False),
    ("03", "analysis/03_daily_numbers.py",
     "reliability of ordinary daily numbers and a simulation of interval coverage", 0.6, False),
    ("04", "analysis/04_daily_numbers_figure.py",
     "figure and table of days needed for daily numbers", 0.1, False),
    ("05", "analysis/05_blocks.py",
     "uncertainty of the habitual distribution from blocks of successive days", 8.2, False),
    ("06", "analysis/06_drift_check.py",
     "is the variance ratio of the level due to a slow drift", 2.2, False),
    ("07", "analysis/07_blocks_figure.py", "figure of block uncertainty and reliability", 0.1, False),
    ("08", "analysis/08_forward_check.py", "does the adjustment predict later days", 3.5, True),
    ("09", "analysis/09_holm_correction.py", "Holm correction of the paired differences", 0.1, False),
    ("10", "analysis/10_forward_figures.py", "figures of the later-days check", 0.1, False),
]


def print_steps(steps):
    """Print number, file, minutes, local file and purpose of every step, then the total minutes."""
    for number, path, purpose, minutes, local in steps:
        local_text = "yes" if local else "no"
        print(f"{number}  {path:<42} {minutes:>4g} min  local file: {local_text:<3}  {purpose}")
    print(f"total: about {sum(step[3] for step in steps):.1f} min")


def run_step(number, path):
    """Run one script in its own process and return its exit code."""
    start = time.time()
    print(f"step {number}: {path}", flush=True)
    code = subprocess.run([sys.executable, path], cwd=ROOT).returncode
    print(f"step {number} finished in {time.time() - start:.0f} s, exit code {code}", flush=True)
    return code


def main():
    """Select the steps from the options and run them in order."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print the steps and run nothing")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--from", dest="first", metavar="N", help="start at step N")
    which.add_argument("--only", nargs="+", metavar="N", help="run only these steps")
    args = parser.parse_args()
    steps = list(STEPS)
    numbers = [s[0] for s in steps]
    asked = args.only or ([args.first] if args.first else [])
    unknown = [n for n in asked if n not in numbers]
    if unknown:
        sys.exit(f"no step numbered {', '.join(unknown)}; the steps are {', '.join(numbers)}")
    if args.first:
        steps = steps[numbers.index(args.first):]
    if args.only:
        steps = [s for s in steps if s[0] in args.only]
    if args.list:
        print_steps(steps)
        return
    for number, path, _, _, _ in steps:
        code = run_step(number, path)
        if code != 0:
            print(f"stopped: step {number} ({path}) exited with code {code}", file=sys.stderr)
            sys.exit(code)


if __name__ == "__main__":
    main()
