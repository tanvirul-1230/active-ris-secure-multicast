# Active RIS secure multicast

Code and data for

> Md. Tanvirul Islam and Muhtasib Farhan, "Secrecy Outage of Active RIS-Assisted Multicast With Cooperating Eavesdroppers and Dependent User Failures."

The package evaluates the finite sums, saddle-point expansions and exponents of the paper and simulates the channel model (3)–(18). It redraws Figs. 3 to 7, every figure of the supplement and every numerical table. Equation numbers in the docstrings are those of the paper, and numbers with an S are those of the supplement. Figs. 1 and 2 are drawings.

## Installation

Python 3.12 or later, no GPU.

```
python -m pip install -r requirements.txt
```

## Use

```
python figures.py fig4                     # curves from the closed forms, stored simulation markers
python figures.py fig4 --simulate          # curves and new markers
python figures.py fig4 --simulate --blocks 8192 --seed 5
python figures.py all
python -m unittest discover -s tests
```

Results are written to `output/` as PDF and CSV files, and to `output/simulated/` with `--simulate`. The simulation uses 2048 blocks per estimate and seed 71224 unless stated otherwise. Colours and labels differ from the printed figures.

The names are those of the paper: P0, P1 and P2 are the phase profiles, FC, C-MRC, C-SC, NC-MRC and NC-SC the eavesdropper modes. Distances are those of the eavesdropper sites from the surface.

## Figures and tables

| Result | Command | Parameters | Time, curves | Time, `--simulate` |
|---|---|---|---:|---:|
| Fig. 3 | `figures.py fig3` | (a), (b) P0, 4 MRC users, K = 256, (c) K = 16, L = 8, d_E = 1, (d) P2, M = N = B = 2, A = 1, unit loads | 28 s | 30 s |
| Fig. 4 | `figures.py fig4` | P2, FC, (a) unit user load, (b) to (d) 4 users, 10 m | 66 s | 53 s |
| Fig. 5 | `figures.py fig5` | P2, 4 MRC users, FC, (a) 10 m, (b) 20 m, K = 64 | 59 s | 53 s |
| Fig. 6 | `figures.py fig6` | (a) P0, K = 256, NC-SC, 20 m, (b) P2 and max-min phases, 4 users, FC, 20 m | 21 s | 2 min |
| Fig. 7 | `figures.py fig7` | P2, 4 users, FC, 20 m, (a) L = 4, (b) L = 2, 4, 8 | 25 s | 58 s |
| Fig. S1.1 | `figures.py s11` | P0, K = 256 | 27 s | 27 s |
| Fig. S1.2 | `figures.py s12` | P0, K = 256, 10 m | 30 s | 19 s |
| Fig. S1.3 | `figures.py s13` | P0, K = 256, NC-SC, distance contours | 4 s | 4 s |
| Fig. S2.1 | `figures.py s21` | P0, FC and C-MRC | 43 s | 32 s |
| Fig. S2.2 | `figures.py s22` | K = 16, L = 8 | 43 s | 29 s |
| Fig. S3.1 | `figures.py s31` | P0, P1, P2, 20 m, K = 64 and 256 | 23 s | 23 s |
| Fig. S4.1 | `figures.py s41` | geometry, drawing from Table II | 22 s | – |
| Fig. S4.2 | `figures.py s42` | training-adjusted rate | 26 s | 20 s |
| Fig. S4.3 | `figures.py s43` | P2, 4 users, FC | 26 s | 24 s |
| Fig. S4.4 | `figures.py s44` | K = 64, 10 m, paired receivers | 21 s | 19 s |
| Fig. S4.5 | `figures.py s45` | P0, N = B = 2 | 26 s | 15 s |
| Fig. S4.6 | `figures.py s46` | P2, 10 m, union targets | 32 s | 35 s |
| Table II | `figures.py tab2` | evaluation parameters | 8 s | – |
| Table S2.1 | `figures.py ts21` | node counts | 22 s | – |
| Table S2.2 | `figures.py ts22` | two groups of four antennas | 8 s | 6 s |
| Table S3.1 | `figures.py ts31` | rates under P2 | 11 s | 11 s |
| Table S4.1 | `figures.py ts41` | phase designs, K = 64, 20 m | 6 s | 1 min |
| Table S4.2 | `figures.py ts42` | first sizes with 1% outage | 6 s | 8 s |
| Table S4.3 | `figures.py ts43` | correlated eavesdroppers | 5 s | 9 s |
| Table S4.4 | `figures.py ts44` | constant loads | 4 s | 7 s |
| Table S4.5 | `figures.py ts45` | crossover in symbols | 8 s | 10 s |
| Table S4.6 | `figures.py ts46` | numerical settings, seeds and blocks of every marker | 5 s | – |

Times are for one process on a desktop processor with several runs at the same time. Small outages in short runs carry large standard errors, which the CSV files state. A larger `--blocks` reduces them.

## Modules

| File | Content |
|---|---|
| `ris/parameters.py` | parameters of Table II, seed and number of blocks |
| `ris/laws.py` | distributions of the eavesdropper and user ratios under P0 |
| `ris/fixed.py` | outage under P0 and the gap between FC and C-MRC |
| `ris/aligned.py`, `ris/saddle.py`, `ris/expansion.py` | outage, joint failures, exponents and sizes under P1 and P2 |
| `ris/channels.py`, `ris/simulate.py` | channel simulation and sampling of rare events |
| `ris/design.py` | max-min phases from exact and noisy pilots, bound for all phases, Fig. 6(b) and Table S4.1 |
| `ris/analysis.py`, `ris/series.py`, `ris/plots.py`, `ris/tables.py` | assignment of the analytical expressions to the panels, input, drawing and tables |
| `data/` | plotted values, see `data/README.md` |
