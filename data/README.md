# Data

| File | Content |
|---|---|
| `markers.csv` | simulated values shown as markers in the figures and as entries of the tables |
| `curves.csv` | values of the plotted curves, used as the reference of the tests |
| `brackets.csv` | intervals of the site distance that contain the outage contours of Fig. S1.3 |

Columns of `markers.csv`: `figure` (command name, `s44` is Fig. S4.4 and `ts43` is Table S4.3), `panel`, `series` (legend entry), `x`, `value`, `se` (standard error),
`seed` and `blocks` (independent fading blocks of the original run, number of realizations of a rare-event estimate where the sampling was tilted).
Columns of `curves.csv`: `figure`, `panel`, `series`, `x`, `value`.
Columns of `brackets.csv`: `users`, `power` in dBm, `level` (outage), `lo` and `hi` in metres.

The seed identifies the original run. Commands with `--simulate` draw smaller samples with their own seed.
