"""Map the printed panels to their analytical expressions."""
import numpy as np

from . import aligned as p2
from . import fixed, laws, saddle
from .parameters import DL, FAR
from .series import references, markers, Series


def evaluate(name, panel, label, x, points):
    """Dispatch by panel. Equations are identified in each numerical function."""
    if name == 'fig3':
        if panel in 'ab':
            return fixed.outage(4, site=x, mode=label, difference=True)
        if panel == 'c':
            return laws.group_means(int(x))[label=='C-SC']
        if label == 'Limit':
            return p2.loss_limit()
        return p2.prediction(int(x), two=True)[label]
    if name == 'fig4':
        if panel == 'a':
            return p2.margin(int(label[1:]), x)
        if panel == 'c':
            return p2.prediction(int(label[1:]), rate=x)['Common']
        return p2.prediction(int(x))[label]
    if name == 'fig5' and panel == 'a':
        if label == 'Bound':
            return p2.sizing_bound(int(x))
        return p2.prediction(int(x))[label]
    if name in ('fig5','s42'):
        k = 256 if name=='s42' and panel=='b' else 64
        return p2.net(k, label, x, p2.rates(k)[label])
    if name == 'fig6' and panel == 'b':
        return p2.outage(int(x), noisy=label.endswith('noisy'))
    if name == 's13':
        m, level = label.split()
        return fixed.contour(int(m[1:]), x, float(level))
    if name == 'fig6' or (name == 's11' and panel == 'b'):
        receiver, m = label.split()
        return fixed.outage(int(m[1:]), power=x, site=20 if name=='fig6' else 10,
                            receiver=receiver)
    if name == 'fig7':
        if panel == 'a':
            return p2.prediction(int(label[1:]), rho=x)['Multicast']
        return p2.critical(int(label[1:]), x)
    if name == 's11' and panel == 'c':
        return fixed.outage(int(label[1:]), site=x)
    if name in ('s11','s12'):
        return laws.pnz(int(x), 'MRC' if name=='s12' else 'SCS', label)
    if name == 's22':
        if panel == 'b':
            table = fixed.counts()
            return table[table[:,0]==x,2][0]
        n = 2 if label.startswith('Two') else 4
        if label.endswith('limit'):
            return (8-n)/7  # Eq. (S2.60)
        return laws.mean_gap(x, n)/laws.mean_gap(x, 1)
    if name == 's31':
        k = 64 if panel=='a' else 256
        if label=='P2':
            return saddle.leading(k, int(x), DL/k, FAR/k)[0]
        return fixed.outage(int(x)-(label=='P1'), site=20, mode='FC', k=k)
    if name in ('s43','ts44'):
        k = int(x)
        if name == 'ts44':
            delta, eps = DL/64, FAR/64
        else:
            de = FAR if label.startswith('20') else DL
            delta, eps = DL/k, de/k
        if label.endswith('Bound'):
            return p2.finite_bound(k, de)
        if label.lower().endswith('corrected'):
            value = saddle.corrected(k, 4, delta, eps)
        else:
            value = saddle.leading(k, 4, delta, eps)[0]
        if panel=='b':
            s = points['a',label.split()[0]]
            value /= s.y[s.x==x][0]
        return value
    if name == 's46':
        return p2.crossing(int(x), float(label))
    if name == 'ts42':
        return p2.sizing_bound(int(x))
    if name in ('ts31','ts45'):
        rates = p2.rates(int(x))
        gross = rates['P2' if label=='median' else 'mean']
        return gross if name=='ts31' else p2.crossover(x, rates['P0'], gross)
    raise KeyError((name, panel, label))


def curves(name, points=None):
    """Use the published abscissas. All ordinates are evaluated here."""
    if points is None:
        points = markers(name)
    results = {}
    for (panel, label), series in references(name).items():
        x = series.x
        if name == 's21':
            level, kind = label.split()
            y = fixed.grid(level)[:,int(kind=='cert')]
        elif name == 's45':
            y = fixed.grid(label)[:,0]
            if panel=='b':
                y = y/points[panel,label].y
        else:
            y = np.array([evaluate(name, panel, label, float(t), points) for t in x])
        results[panel,label] = Series(x, y)
    return results
