"""CSV versions of the numerical tables."""
import csv
from dataclasses import asdict

from .fixed import counts
from .parameters import BASE, KAPPA, DL, DE
from .series import DATA


def settings():
    """Table S4.6. List the block number and the seed of every simulation."""
    yield ('command','panel','series','x','seed','blocks','analytical_setting')
    methods = {
        'fig3': ('FC gap, 4.93e-9','other gaps, 2e-5','group means','190/4096/144'),
        'fig4': ('3000 x 60 + refinement','150/8192/256, cap 26',
                 '150/8192/256, 17 rates','150/8192/256, cap 62'),
        'fig5': ('150/8192/256, cap 62 and bound','48001 terms'),
        'fig6': ('power, 2e-5','150/8192/256, 560 steps, 70 trials'),
        'fig7': ('1600 odds, 150/8192/256','critical correlation'),
        's11': ('PNZ, caps 60 and 900','power, 2e-5','distance, 2e-5'),
        's12': ('PNZ, caps 60 and 900',), 's13': ('distance, 2e-5 and secant',),
        's21': ('160 x 160, q=512 to 4096',)*3,
        's22': ('group means','777 nodes'),
        's31': ('P0/P1, 2e-5 and P2 leading saddle',)*2,
        's42': ('48001 terms','120001 terms'),
        's43': ('220 cells, 41 tilts and saddle','saddle ratios'),
        's44': ('conditional FC','conditional gaps','explicit channels'),
        's45': ('160 x 160','160 x 160 and FC scores'),
        's46': ('118/6144/160','conditional FC'),
        'ts21': ('777 nodes',), 'ts22': ('paired channels',),
        'ts31': ('median and mean rates',), 'ts41': ('560 steps, 70 trials',),
        'ts42': ('60 cells, 21 tilts',), 'ts43': ('explicit channels',),
        'ts44': ('saddle, degree 6',), 'ts45': ('rate crossovers',)
    }
    seen = set()
    with (DATA/'markers.csv').open(newline='',encoding='utf8') as f:
        for row in csv.DictReader(f):
            name, p = row['figure'], row['panel']
            if p == 'scores':
                p = 'a'
            i = 'abcd'.index(p) if p in 'abcd' else 0
            seen.add((name,i))
            yield (name,row['panel'],row['series'],row['x'],row['seed'],
                   row['blocks'],methods[name][i])
    for name, fields in methods.items():
        for i, method in enumerate(fields):
            if (name,i) not in seen:
                yield name,'abcd'[i],'','','','',method


def rows(name, lines, points, simulated):
    """Assemble the displayed statistics. Eq. (18) gives the training durations in S4.2."""
    if name=='tab2':
        yield 'parameter','value'
        yield from asdict(BASE).items()
        yield from [('profile','P0'),('user_receiver','MRC'),
                    ('kappa',KAPPA),('d_L',DL),('d_E',DE)]
    elif name=='ts21':
        yield 'tolerance','exact','certified','width_K','width_B','width_N'
        for tol, n, passed, *widths in counts():
            yield tol,int(n),int(passed),*widths
    elif name=='ts22':
        names = ('Contiguous','Separated','Difference')
        yield ['rho']+[c for n in names for c in (n,n+'_se')]
        for i,rho in enumerate(points['a',names[0]].x):
            yield [rho]+[v for n in names for v in
                         (points['a',n].y[i],points['a',n].se[i])]
    elif name in ('ts31','ts44','ts45'):
        sim = points['a','Simulation']
        labels = ['lead','corrected'] if name=='ts44' else ['median','mean']
        yield 'K','simulation','se',*labels
        for i,k in enumerate(sim.x):
            yield int(k),sim.y[i],sim.se[i],*(lines['a',key].y[i] for key in labels)
    elif name=='ts41':
        yield 'design','outage','se'
        for (_,label), s in sorted(points.items(),key=lambda item:item[1].x[0]):
            yield label,s.y[0],s.se[0]
    elif name=='ts42':
        yield 'criterion','first_K','one_symbol','half_data'
        for (_,key), s in (points|lines).items():
            passed = s.x[s.y<=.01]
            if len(passed):
                k = int(passed[0])
                yield key,k,k+BASE.pilots+1,2*(k+BASE.pilots)
            else:
                yield key,'>320','',''
    elif name=='ts43':
        yield 'K','rho','case','outage','se','zero_event_limit'
        for (k,label), s in sorted(points.items(),key=lambda item:int(item[0][0])):
            for x,y,se in zip(s.x,s.y,s.se):
                limit = ''
                if y==0:
                    limit = 'unresolved' if simulated else ('<2e-5' if 'Four' in label else '<1e-4')
                yield k,x,label,y,se,limit
    elif name=='ts46':
        yield from settings()


def write_table(path, name, lines, points, simulated):
    with path.open('w', newline='', encoding='utf8') as f:
        csv.writer(f).writerows(rows(name,lines,points,simulated))
