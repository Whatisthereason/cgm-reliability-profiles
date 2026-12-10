# cgm-reliability-profiles

How many days of continuous glucose monitoring (CGM) tell you what a person's glucose is usually like?

A CGM record lasts days or weeks and is usually boiled down to a few numbers, such as mean glucose or time in range (the share of readings between 70 and 180 mg/dL). Those numbers are read as properties of the person. But a short record is only a sample of that person's glucose, so every such number is uncertain, and by how much depends on the length of the record and on how much the person's glucose changes from day to day. This code measures that uncertainty on two public data sets and tests a simple correction for it.

## What the code does

1. **Describes a record by its whole distribution**, not only by a few numbers: the sorted readings, summarised on a grid of 200 quantile levels.
2. **Measures reliability.** Two records taken next to each other from the same person should agree. Reliability says how much of the difference between people is real rather than day-to-day noise.
3. **Corrects a short record.** It is pulled towards the average of the other people, more strongly the less reliable it is. The pull for one person is estimated from the other people only.
4. **Checks the result against the person's later days.** The raw record and the corrected one are compared with the same person's later days; the distance between two distributions is the Wasserstein distance, in mg/dL.

Data sets: CGMacros (42 people with normal glucose, prediabetes or type 2 diabetes, about 10 days each) and OhioT1DM (12 people with type 1 diabetes, about 8 weeks each).

![Distance to later days by length of the record](results/s6_figure_errors.png)

## Quick start

The project is set up with [uv](https://docs.astral.sh/uv/). The `command -v uv` line below installs uv if it is missing; `uv sync` then installs the exact package versions recorded in `uv.lock` and downloads Python 3.11 if you do not have it (tested on Linux).

```
git clone https://github.com/Whatisthereason/cgm-reliability-profiles.git
cd cgm-reliability-profiles
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; . "$HOME/.local/bin/env"; }
uv sync                              # creates .venv with the versions in uv.lock
uv run pytest tests/test_core.py     # checks on synthetic data, a few seconds
```

The raw data are not included; both data sets are needed. `data/README.md` says where to get them and where to put the files. Then:

```
uv run python analysis/run_all.py --list    # the steps, with approximate run times
uv run python analysis/run_all.py           # all steps, about 15 minutes on a 12-thread CPU
uv run pytest                               # adds the checks on the real data
```

`run_all.py` runs the numbered scripts in `analysis/` in order and stops at the first error. `--from 05` continues from a step and `--only 09 10` runs single steps. Tables and figures are written to `results/`; files that show values of single people go to `results/local/`, which git ignores.

## What is where

```
src/cgm_reliability/   the method (core.py), reading and cleaning the raw files (data.py)
analysis/              numbered scripts 00 to 10 and run_all.py
tests/                 tests on synthetic and on real data; tests/reference holds tables to compare with
results/               group-level tables (csv) and figures (png) written by the scripts
data/README.md         where to get the raw data and where to put it
```

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The raw data have their own terms of use, which you must follow. If you use this work, please also cite the data sets:

- Das, Gutierrez-Osuna, Kerr, Mortazavi et al. CGMacros: a pilot scientific dataset for personalized nutrition and diet monitoring. Scientific Data, 2025. doi 10.1038/s41597-025-05851-7
- Marling and Bunescu. The OhioT1DM dataset for blood glucose level prediction: update 2020. CEUR Workshop Proceedings 2675, 2020.
