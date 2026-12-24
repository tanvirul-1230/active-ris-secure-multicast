"""P0 success polynomials and the paired cooperation test."""
import csv
from functools import lru_cache

import numpy as np
from scipy import special as sp
from .series import DATA

from .parameters import BASE, KAPPA, DL, THETA, TOLERANCES, SIZES
from .laws import coefficients, fc, gap, polynomial_weights, survival, user_survival


@lru_cache(None)
def inverse_moments(k, cells):
    """Eq. (S1.20), truncated inverse moments through degree three on each cell."""
    # Integrate a cubic in x=K/G on each interval using exact incomplete gammas.
    # Use local polynomials to avoid the large alternating global coefficients.
    lo, hi = sp.gammaincinv(k, [1e-13, 1-1e-13])
    g = np.linspace(lo, hi, cells+1)
    x = k/g
    grid = np.linspace(x[:-1], x[1:], 4).T
    moments = []
    scale = 1.
    for i in range(4):
        if i:
            scale *= k/(k-i)
        moments.append(scale*np.diff(sp.gammainc(k-i, g)))
    basis = grid[:, None, :]**np.arange(4)[None, :, None]
    weights = np.linalg.solve(basis, np.stack(moments, axis=1)[..., None])
    return grid.ravel()/k, weights.ravel()


def projection(k, m, power, site, mode, receiver, difference, cells):
    """Eqs. (26), (40), (S1.20)–(S1.21). Polynomial pairing on the success triangle."""
    v, dl, de = BASE.loads(k, power, site)
    inverse, w = inverse_moments(k, cells)
    shift = v*inverse[:, None]
    # S(h) is below 1e-12 on all the plotted grids. Use a cosine basis for
    # the beta moments of the product, with b=x+(h-x)u and r=(b-x)/theta.
    h = min(.95, (42/m + 3)/(dl+k-1))
    u, weights = polynomial_weights(8*cells)
    width = np.maximum(h-shift, 0.)
    b = shift+width*u
    r = width*u/THETA
    f = user_survival(b, k, dl, m, receiver, density=True)
    if difference:
        factor = gap(r, k, de) if mode == "C-MRC" else fc(r, k, de)-survival(r, k, de, mode)
    else:
        factor = 1-survival(r, k, de, mode)
    value = w @ ((width*f*factor) @ weights)
    return float(value if difference else 1-value)


@lru_cache(8192)
def outage(m, power=10., site=10., mode="NC-SC", receiver="MRC", k=256, difference=False):
    """Eqs. (26), (40), (S1.21) with the absolute stopping scales of Table S4.6."""
    tolerance = 4.93e-9 if difference and mode == "C-MRC" else 2e-5
    last = None
    for cells in (8, 16, 32, 64):
        value = projection(k, m, power, site, mode, receiver, difference, cells)
        if last is not None and abs(value-last) < tolerance:
            return value
        last = value
    raise ArithmeticError(f"Outage projection did not settle at M={m}, K={k}, r={site}")


@lru_cache(None)
def brackets():
    """Site-distance sampling intervals, Fig. 6(b) and Table S4.6."""
    with (DATA/'brackets.csv').open(newline='', encoding='utf8') as f:
        return {(int(r['users']),round(float(r['power']),9),float(r['level'])):
                (float(r['lo']),float(r['hi'])) for r in csv.DictReader(f)}


def contour(m, power, level):
    """Eq. (26). Secant readout using the two sampled site distances in Fig. 6(b)."""
    lo, hi = brackets()[m,round(power,9),level]
    left, right = outage(m,power,lo), outage(m,power,hi)
    if not right <= level <= left:
        raise ArithmeticError(f"Unbracketed contour at {power} dBm")
    return lo+(hi-lo)*(left-level)/(left-right)


@lru_cache(6)
def rectangles(k, q):
    """Eqs. (S2.15)–(S2.16). Exact probability mass in a ratio and v/G box."""
    b = np.linspace(0, min(.98, 18/(k+10)), q+1)
    s = user_survival(b, k, 1, 4)
    ends = KAPPA/sp.gammaincinv(k, [1-1e-11, 1e-11])
    x = np.r_[0., np.geomspace(ends[0], min(1., ends[1]), q//8), 1.]
    mass = -np.diff(s)[:, None]*np.diff(np.r_[0, sp.gammaincc(k, KAPPA/x[1:])])
    lo = np.maximum(0., b[:-1, None]-x[None, 1:])
    hi = np.maximum(0., b[1:, None]-x[None, :-1])
    return lo/(THETA-lo), hi/(THETA-hi), mass, s[-1]


def enclosure(k, sites, antennas, d, q):
    """Eq. (S2.16). Sum the componentwise maxima and minima of Eq. (37)."""
    if antennas == 1:
        return 0., 0.
    lo, hi, mass, tail = rectangles(k, q)
    count = sites*antennas
    left = lo**count*np.exp(-d*lo-k*np.log1p(lo))
    right = hi**count*np.exp(-d*hi-k*np.log1p(hi))
    lower = upper = 0.
    for i, a in enumerate(coefficients(k, sites, count, d)):
        offset = d+k+i-count
        root = np.hypot(offset, 2*np.sqrt(d*count))
        peak = 2*count/(root+offset) if offset >= 0 else (root-offset)/(2*d)
        mid = peak**count*np.exp(-d*peak-(k+i)*np.log1p(peak))
        lower += a*np.sum(mass*np.minimum(left, right))
        upper += a*np.sum(mass*np.where(hi < peak, right, np.where(lo > peak, left, mid)))
        left /= 1+lo
        right /= 1+hi
    return max(0., lower-2e-12), min(1., upper+tail+2e-12)


@lru_cache(None)
def norm_grid(k):
    """Eq. (40), Table S4.6. The 160-point log-norm factor of the S2 grid."""
    x, w = sp.roots_legendre(160)
    x, w = (1+x)/2, w/2
    a, b = np.log([sp.gammaincinv(k, 1e-15), sp.gammainccinv(k, 1e-15)])
    lg = a+(b-a)*x
    return x, w, KAPPA*np.exp(-lg[:, None]), w*(b-a)*np.exp(k*lg-np.exp(lg)-sp.gammaln(k))


@lru_cache(None)
def gap_node(k, sites, antennas, load):
    """Eqs. (37), (40), (S2.16), with the 160 by 160 rule in Table S4.6."""
    if antennas == 1:
        return 0., 0.
    d = load*k
    x, w, shift, wg = norm_grid(k)
    hi = np.maximum(1-shift, 0)/THETA
    scale = 1/(2+d+k)
    den = scale+hi*(1-x)
    r = hi*scale*x/den
    jac = hi*scale*(hi+scale)/den**2
    density = user_survival(shift+THETA*r, k, 1., 4, density=True)
    exact = wg @ ((THETA*jac*density*gap(r, k, d, sites, sites*antennas)) @ w)
    for q in (512, 1024, 2048, 4096):
        lower, upper = enclosure(k, sites, antennas, d, q)
        if not any(lower <= e < upper for e in TOLERANCES):
            break
    if not lower-5e-12 <= exact <= upper+5e-12:
        raise ArithmeticError("Gap outside the (S2.16) enclosure")
    return float(exact), float(upper)


def dimensions(label):
    """Table S2.1 sweeps in K, B and N."""
    v = int(label[1:])
    return {'K': (v, 2, 2), 'B': (4, 2, v), 'N': (4, v, 2)}[label[0]]


@lru_cache(None)
def grid(label):
    """Eqs. (40), (S2.16), 37 logarithmic loads per row of Table S2.1."""
    return np.array([gap_node(*dimensions(label), float(x))
                     for x in np.geomspace(.002, 200, 37)])


@lru_cache(None)
def counts():
    """Eq. (S2.16), node totals and interpolated width ratios in Table S2.1."""
    panels = [np.stack([grid(f"{key}{j}") for j in levels])
              for key, levels in [('K', SIZES), ('B', range(1, 7)), ('N', range(1, 7))]]
    table = []
    for tol in TOLERANCES:
        exact, upper = np.sum(np.concatenate(panels) <= tol, axis=(0, 1))
        row = [tol, exact, upper]
        for panel in panels:
            a, b = panel[:, :-1], panel[:, 1:]
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            frac = np.where(hi <= tol, 1., np.maximum(0., (tol-lo)/np.maximum(hi-lo, 1e-35)))
            x, y = np.sum(frac, axis=(0, 1))
            row.append(y/x)
        table.append(row)
    return np.array(table)
