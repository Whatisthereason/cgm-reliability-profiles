# Raw data

The raw data are not part of this repository and cannot be redistributed. Both data sets are needed.

| Data set | Content | How to get it |
|---|---|---|
| CGMacros | 45 people with a Dexcom G6 Pro and a Libre Pro worn together, glucose on a 1-minute grid | PhysioNet, doi 10.13026/3z8q-x658; paper: Das et al. 2025, doi 10.1038/s41597-025-05851-7 |
| OhioT1DM | 12 people with type 1 diabetes, 5-minute sensor readings, 2018 and 2020 releases | On request from the maintainers, https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html; paper: Marling and Bunescu 2020 |

Check the terms of use of each data set before you use or share anything derived from it.

## Where to put the files

Under `data/raw/` (or in any folder named by the environment variable `CGM_DATA_ROOT`), with these paths:

```
data/raw/cgmacros/CGMacros/bio.csv
data/raw/cgmacros/CGMacros/CGMacros-001/CGMacros-001.csv
...
data/raw/cgmacros/CGMacros/CGMacros-045/CGMacros-045.csv
data/raw/OhioT1DM/2018/train/559-ws-training.xml
data/raw/OhioT1DM/2018/test/559-ws-testing.xml
data/raw/OhioT1DM/2020/train/...
data/raw/OhioT1DM/2020/test/...
```

## Check that the files are the ones used

`python analysis/00_build_day_tables.py` first compares the sha256 checksum of all 70 files (46 from CGMacros, 24 from OhioT1DM) with `src/cgm_reliability/data_manifest.json`. The checksums were taken from the copies that produced the results in this repository. If a file differs, for example in a newer release of a data set, the script lists the differing files and stops. With `--no-hash-check` it continues with a warning, and the results may then differ from those in `results/`.

## What the analysis writes here

`data/derived/` holds the day tables that step 00 builds from the raw data. It is rebuilt on demand and not tracked by git.
