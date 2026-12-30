PsrPopPy-G
========

Multi-wavelength Pulsar Population Synthesis
-----------

PsrPopPy-G extends PsrPopPy2 to perform multi-wavelength population synthesis of Galactic millisecond pulsars (MSPs) and canonical pulsars (CPs). The methodology is described in [Tabassum & Lorimer (2025)](https://doi.org/10.3847/1538-4357/ade13f) ([arXiv:2504.02677](https://arxiv.org/abs/2504.02677)).

The simulation first accounts for radio survey selection effects. Gamma-ray selection effects are then applied to the full simulated population, including pulsars undetected by the radio surveys.

For MSPs, `minipsrpoppy-msp.py` generates a synthetic population using a modified version of the PsrPopPy2 framework and applies radio selection effects using the survey definitions provided in `surveys/msp/`.

For CPs, `minipsrpoppy-cp.py` takes a catalog of evolved pulsars as input and applies radio selection effects using the survey definitions provided in `surveys/cp/`. The Fortran program `fortran-code/evolve_cp.f` models the spin evolution of CPs following [Johnston & Karastergiou (2017)](https://doi.org/10.1093/mnras/stx377) ([arXiv:1702.03616](https://arxiv.org/abs/1702.03616)). I adapted this program from code kindly provided by Simon Johnston.
 
### Python scripts

| Population | Radio population synthesis and selection | Gamma-ray selection |
|------------|------------------------------------------|---------------------|
| MSPs | `minipsrpoppy-msp.py` | `gammaray-filter-msp.py` |
| CPs | `minipsrpoppy-cp.py` | `gammaray-filter-cp.py` |

Both radio synthesis scripts import `python_functions.py`, which contains shared routines for random sampling, pulsar evolution, luminosity calculations and coordinate transformations.

### Supporting files

The `fortran-code/` directory contains the CP evolution program
`evolve_cp.f` and its supporting routines, `normal.f` and `ran1.f`.
These are written in Fortran 77 and can be compiled using `gfortran`.

The radio survey definitions used in Tabassum & Lorimer (2025)
are provided in `surveys/msp/` and `surveys/cp/`. Both radio
synthesis scripts locate these files relative to their own location,
allowing the scripts to be run from any working directory.

### External dependencies

Radio population synthesis requires four Fortran shared libraries and a sky temperature lookup table from [PsrPopPy2](https://github.com/devanshkv/PsrPopPy2).

Instructions for compiling the required libraries are provided in the [Installation](#installation) section.

Gamma-ray selection requires the Fermi-LAT all-sky sensitivity map from the [Third Fermi-LAT Catalog of Gamma-ray Pulsars](https://fermi.gsfc.nasa.gov/ssc/data/access/lat/3rd_PSR_catalog/).

The map used in this work can be downloaded directly from [3PC_SensitivityMap_20230629.fits](https://fermi.gsfc.nasa.gov/ssc/data/access/lat/3rd_PSR_catalog/3PC_SensitivityMap_20230629.fits).

## Software requirements

The MSP and CP Python workflows have been tested on Linux (x86_64) using Python 3.11.12 and the following packages.

| Package | Tested version |
|---------|----------------|
| NumPy | 1.26.4 |
| SciPy | 1.15.2 |
| pandas | 2.2.3 |
| PyGEDM | 4.0.1 |
| healpy | 1.18.1 |

Other versions may also be compatible.

The radio synthesis scripts additionally require Fortran shared libraries and a sky temperature lookup table from PsrPopPy2. The shared libraries were compiled using GNU Fortran (gfortran) 13.3.0.

## Installation

### Python dependencies

I recommend creating a dedicated Python environment for PsrPopPy-G and installing the packages listed above.

### PsrPopPy2

The version of PsrPopPy2 used for testing corresponds to [commit ceb5c73](https://github.com/devanshkv/PsrPopPy2/tree/ceb5c731a8e54d92da3454b26747dd458430706a).

The following instructions assume that PsrPopPy-G and PsrPopPy2 are located in the same parent directory.

Starting from the PsrPopPy-G directory, clone PsrPopPy2 and check out the version used for testing.

```bash
cd ..
git clone https://github.com/devanshkv/PsrPopPy2.git
cd PsrPopPy2
git checkout ceb5c731a8e54d92da3454b26747dd458430706a
```

Compile the required Fortran shared libraries.

```bash
cd lib/fortran

make OSTYPE=linux GF=gfortran \
    libne2001.so libykarea.so libsla.so libvxyz.so
```

Verify that the following files are present in the
`PsrPopPy2/lib/fortran/` directory.

- `libne2001.so`
- `libykarea.so`
- `libsla.so`
- `libvxyz.so`
- `lookuptables/tsky.ascii`

Return to the PsrPopPy-G directory before running the examples below.

```bash
cd ../../../PsrPopPy-G
```
Usage
------------
The paths to the required input files and output directories can be provided as command line arguments. The radio survey files are read automatically from the `surveys/msp` and `surveys/cp` directories for MSPs and CPs respectively.

For the examples below, I assume that PsrPopPy-G and PsrPopPy2 are in the same parent directory and that the Fermi-LAT sensitivity map is also located in that directory. All commands below are run from the PsrPopPy-G directory. Change the paths as needed depending on where you have these files located.

The output directories will be created by the scripts. If an output directory already exists, the script will exit to avoid overwriting results from a previous run.

### MSPs:

To simulate a population of MSPs accounting for radio selection effects, run:

```bash
python minipsrpoppy-msp.py \
    --fortran-dir ../PsrPopPy2/lib/fortran \
    --output-dir runs/msp-001/radio
```

This will output two CSV files, `all-radio.csv` and `detect-radio.csv`. `all-radio.csv` contains all pulsars beaming towards Earth that were generated. `detect-radio.csv` contains only those pulsars which were detectable by the radio surveys specified.

With the default surveys, the simulation continues until at least 92 radio detections have been made.

Next, to apply gamma-ray selection effects, run:

```bash
python gammaray-filter-msp.py \
    --input runs/msp-001/radio/all-radio.csv \
    --fermi-map ../3PC_SensitivityMap_20230629.fits \
    --output-dir runs/msp-001/gamma
```

Make sure to use `all-radio.csv` as the input here since we also want to account for pulsars which are detectable in gamma-rays but were undetectable by the radio surveys.

This script outputs seven CSV files containing pulsars detectable by Fermi-LAT assuming different gamma-ray luminosity models:

- `detc-2dplane.csv`
- `detc-3dplane.csv`
- `detc-bpl.csv`
- `detc-loglum.csv`
- `detc-og.csv`
- `detc-pspc.csv`
- `detc-tpc.csv`

### CPs:

`minipsrpoppy-cp.py` requires a catalog of evolved CPs as input. The Python workflow was tested using a catalog containing 1,961,760 rows. The number of pulsars required to reach the target number of radio detections depends on the underlying population and survey selection effects.

The input should be a whitespace-separated text file containing the following five columns in order:
1. Age (Myr)
2. Evolved period (s)
3. Period derivative (s/s)
4. Magnetic inclination angle (degrees)
5. Braking index

Assuming the file containing the evolved CPs is called `evolved-cps.txt` and is located in the parent directory, run:

```bash
python minipsrpoppy-cp.py \
    --evolved-cps ../evolved-cps.txt \
    --fortran-dir ../PsrPopPy2/lib/fortran \
    --output-dir runs/cp-001/radio
```

This will output the same two CSV files as in the case of MSPs described above. With the default surveys, the simulation continues until at least 1323 radio detections have been made or the list of evolved CPs has been exhausted, whichever happens first.

Gamma-ray selection effects can then be applied in a similar manner to the MSP case by using `gammaray-filter-cp.py`:

```bash
python gammaray-filter-cp.py \
    --input runs/cp-001/radio/all-radio.csv \
    --fermi-map ../3PC_SensitivityMap_20230629.fits \
    --output-dir runs/cp-001/gamma
```

This will output three CSV files containing pulsars detectable by Fermi-LAT assuming different gamma-ray luminosity models:

- `detc-2dplane.csv`
- `detc-3dplane.csv`
- `detc-edot.csv`

## Reproducibility

An optional random seed can be provided using `--seed` for each of the four scripts used for radio population synthesis and gamma-ray selection. To reproduce a simulation, use the same input files and seeds and set `PYTHONHASHSEED=0` before running Python.

For example:

```bash
export PYTHONHASHSEED=0
```

Exact reproducibility has been tested within the same software environment.

## Software history and acknowledgments

PSRPOP was originally developed by Duncan R. Lorimer for simulating Galactic pulsar populations and modeling radio survey selection
effects. A description of its application can be found in [Lorimer et al. (2006)](https://doi.org/10.1111/j.1365-2966.2006.10887.x) ([arXiv:astro-ph/0607640](https://arxiv.org/abs/astro-ph/0607640)).

[PsrPopPy](https://github.com/samb8s/PsrPopPy) is a Python implementation of PSRPOP developed by Sam Bates and collaborators,
as described in [Bates et al. (2014)](https://doi.org/10.1093/mnras/stu157) ([arXiv:1311.3427](https://arxiv.org/abs/1311.3427)). [PsrPopPy2](https://github.com/devanshkv/PsrPopPy2) subsequently extended its functionality.

I developed PsrPopPy-G by extending PsrPopPy2 to incorporate multi-wavelength population synthesis and gamma-ray selection effects under different gamma-ray luminosity models.
