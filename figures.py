"""Reproduce one figure or numerical table, or the entire set."""
import argparse
import os
from pathlib import Path
from time import perf_counter

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

from ris.analysis import curves
from ris.parameters import BLOCKS, SEED
from ris.series import FIGURES, TABLES, markers, save_series
from ris.simulate import simulate
from ris.tables import write_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=(*FIGURES,*TABLES,'all'))
    parser.add_argument('--simulate',action='store_true',help='draw new channel blocks')
    parser.add_argument('--blocks',type=int,default=BLOCKS,help=f'blocks per estimate (default {BLOCKS})')
    parser.add_argument('--seed',type=int,default=SEED,help=f'simulation seed (default {SEED})')
    parser.add_argument('--output',type=Path,default=Path('output'),help='output directory')
    args = parser.parse_args()
    if args.blocks<2 or args.seed<0:
        parser.error('use at least two blocks and a nonnegative seed')
    directory = args.output/'simulated' if args.simulate else args.output
    directory.mkdir(parents=True,exist_ok=True)
    commands = FIGURES+TABLES if args.command=='all' else [args.command]
    for name in commands:
        start = perf_counter()
        points = simulate(name,args.blocks,args.seed) if args.simulate else markers(name)
        lines = curves(name,points)
        csv_path = directory/f'{name}.csv'
        if name in FIGURES:
            from ris.plots import render
            render(name,lines,points,directory/f'{name}.pdf')
            if lines or points:
                save_series(csv_path,lines,points)
        else:
            write_table(csv_path,name,lines,points,args.simulate)
        print(f'{name:6} {perf_counter()-start:6.2f} s',flush=True)


if __name__=='__main__':
    main()
