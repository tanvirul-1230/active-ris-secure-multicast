"""CSV records keyed by figure, panel and legend entry."""
import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1]/'data'
FIGURES = ('fig3','fig4','fig5','fig6','fig7','s11','s12','s13','s21','s22','s31',
           's41','s42','s43','s44','s45','s46')
TABLES = ('tab2','ts21','ts22','ts31','ts41','ts42','ts43','ts44','ts45','ts46')


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    se: np.ndarray | None = None


@lru_cache(None)
def read(name, filename):
    """Load one set of reference or marker records in increasing x order."""
    groups = defaultdict(list)
    with (DATA/filename).open(newline='', encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['figure'] == name:
                groups[row['panel'], row['series']].append(
                    (float(row['x']), float(row['value']), float(row.get('se') or 'nan')))
    return {key:Series(*np.array(rows).T) for key, rows in groups.items()}


def markers(name):
    return read(name,'markers.csv')


def references(name):
    return read(name,'curves.csv')


def save_series(path, lines, points):
    """Write full computed series for inspection without changing the input data."""
    with path.open('w',newline='',encoding='utf8') as f:
        out = csv.writer(f)
        out.writerow(['kind','panel','series','x','value','se'])
        for kind, group in [('analysis',lines), ('simulation',points)]:
            for (p, label), series in group.items():
                for j, (x, value) in enumerate(zip(series.x, series.y)):
                    se = series.se[j] if series.se is not None else np.nan
                    out.writerow([kind,p,label,x,value,se if np.isfinite(se) else ''])
