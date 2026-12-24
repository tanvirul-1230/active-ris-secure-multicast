"""Ratio distributions, finite atom sums and series for independent phases."""
from functools import lru_cache
from math import comb, factorial, log, fsum

import numpy as np
from scipy import special as sp
from scipy.fft import dct

from .parameters import BASE, DL, FAR, KAPPA, THETA


def user_survival(r, k, d, m, receiver="MRC", density=False):
    """Eqs. (20), (21) and (S1.5), with two branches per user."""
    b = np.minimum(r, 1-1e-15)
    t = b/(1-b)
    n = k-1
    q = np.exp(-d*t + n*np.log1p(-b))
    slope = (d/(1-b) + n)/(1-b)
    if receiver == "MRC":
        s = q*(1+d*t+n*b)
        f = q*(slope*(d*t+n*b) + n*t)
    else:
        s = q*(2-q)
        f = 2*(1-q)*slope*q
    return m*s**(m-1)*f if density else s**m


def fc(r, k, d, antennas=4):
    """Eq. (24). Collect equal powers of the odds in the count CDF."""
    b = np.clip(r, 0, 1-1e-15)
    t = b/(1-b)
    if antennas == 4:
        n = k-1
        z = d*t
        u = 1 + z*(1 + z*(.5+z/6))
        u += n*t*(1 + z*(1+z/2) + (n-1)*t*(.5+z/2+(n-2)*t/6))
    else:
        u = sum(comb(k-1, j)*t**j * (d*t)**(i-j)/factorial(i-j)
                for i in range(antennas) for j in range(i+1))
    return np.exp(-d*t + (k-1)*np.log1p(-b))*u


@lru_cache(None)
def coefficients(k, sites, count, d):
    """Eqs. (37) and (S2.53). Count marked subsets at each degree."""
    lost = count-sites
    terms = []
    for i in range(lost):
        a = 0.
        for ell in range(i+1, count):
            hits = sum(comb(lost, j)*comb(sites-1, ell-j)
                       for j in range(i+1, min(lost, ell)+1))
            p = hits/comb(count-1, ell)
            power = count-1-ell
            a += comb(k-1+i, ell)*p*d**power/factorial(power)
        terms.append(a)
    return tuple(terms)


def gap(r, k, d, sites=2, count=4):
    """Eq. (37), survival difference FC minus C-MRC."""
    t = r/(1-r)
    a = coefficients(k, sites, count, d)
    if not a:
        return np.zeros_like(r)
    return (np.exp(-d*t+k*np.log1p(-r))*t**count
            * np.polynomial.polynomial.polyval(1-r, a))


def kernel(c, power, order, depth=32):
    """Eqs. (30), (S1.80). Backward ratios of J avoid subtracting large terms."""
    # J_j/J_(j-1) follows by differentiating exp(-ct) t^j (1+t)^(1-r).
    ratio = 0.
    product = 1.
    if order < 100:
        # A positive continued fraction remains stable at small decay.
        # j J_(j-1,r) = c J_(j,r) + r J_(j,r+1).
        for j in range(1, power+2):
            for i in range(240, -1, -1):
                ratio = (j+i)/(c+(order+i)/(1+ratio))
            if j == 1:
                first = ratio
            if j <= power:
                product *= ratio
        return product/(c+order-1+c*first)
    for j in range(power+depth, 0, -1):
        ratio = j/(c+order-j-1 + c*ratio)
        if j <= power:
            product *= ratio
    return product/(c+order-1+c*ratio)


def selected_survival(r, k, d, groups=(2, 2)):
    """Eqs. (S1.81), (S1.82) and the two-group denominator of Supplement S2-XI-C."""
    # For two groups D=d+W+dE/(d+X). Average exp(-zD) and D exp(-zD)
    # using E[1/(a+X)] = J_(0,K-1)(a). Poles have degree at most two.
    t = r/(1-r)
    rates = [i for size in groups for i in range(1, size+1)]
    result = np.zeros_like(t)
    for a in sorted(set(rates)):
        other = [i for i in rates if i != a]
        lead = np.prod([i/(i-a) for i in other])
        z = a*t
        v = d*(1+z)
        h = kernel(v, 0, k-1, 90 if k < 32 else 18)
        laplace = np.exp(-d*z-(k-2)*np.log1p(z))
        scale = 1-d*z*h
        term = scale
        if rates.count(a) == 2:
            slope = (1+(k-2)/v)*h - 1/v
            term = (1-a*sum(1/(i-a) for i in other))*scale
            term += z*((d+(k-2)/(1+z))*scale+d*h+d*d*z*slope)
        result += lead*laplace*term
    return result


def survival(r, k, d, mode):
    """Eqs. (22)–(24), (37), (S1.82), evaluated on ratio coordinates."""
    if mode == "FC":
        return fc(r, k, d)
    if mode == "C-MRC":
        return fc(r, k, d)-gap(r, k, d)
    if mode == "C-SC":
        return selected_survival(r, k, d)
    if mode == "NC-MRC":
        p = user_survival(r, k, d, 1)
        return p*(2-p)
    if mode == "NC-SC":
        q = np.exp(-d*r/(1-r)+(k-1)*np.log1p(-r))
        return q*(4-q*(6-q*(4-q)))
    raise ValueError(mode)


def user_atoms(k, m, receiver):
    """Eqs. (20), (21), (S1.53). Entries are coefficient, decay, power and order."""
    n = k-1
    if receiver == "SCS":
        return [((-1)**j*comb(m, j)*2**(m-j), (m+j)*DL, 0, (m+j)*n)
                for j in range(m+1)]
    poly = np.polynomial.polynomial.polypow([1, 1+DL+n, DL], m)
    return [(a, m*DL, i, m*k) for i, a in enumerate(poly)]


def eve_atoms(k, d, mode):
    """Eqs. (22)–(24), (37), (S1.83). Signed terms of F_T minus one."""
    n = k-1
    if mode == "NC-SC":
        return [((-1)**i*comb(4, i), i*d, 0, i*n) for i in range(1, 5)]
    if mode == "NC-MRC":
        return [(scale*a, j*d, i, j*k) for j, scale in [(1, -2), (2, 1)]
                for i, a in enumerate(np.polynomial.polynomial.polypow([1, d+k, d], j))]
    atoms = [(-sum(comb(n, h)*d**(i-h)/factorial(i-h) for h in range(i+1)),
              d, i, n) for i in range(4)]
    if mode == "C-MRC":
        atoms += [(a, d, 4, k+i) for i, a in enumerate(coefficients(k, 2, 4, d))]
    return atoms


@lru_cache(None)
def selected_density():
    """Eqs. (S1.33)–(S1.43), (S1.64), (S1.65). C-SC caps 60 and 900."""
    # For B=N=2, w_j=(j+1)/2^(j+2). Apply the two-slope kernel to each
    # conditional density before pairing it with the user atoms.
    n = BASE.K-1
    series = []
    for j in range(61):
        r = 4+j
        h = np.arange(901)
        weights = np.zeros_like(h, dtype=float)
        for i, scale in enumerate((DL+n-1, 1.)):
            for l in range(r-i):
                shape = n+l
                nb = np.exp(sp.gammaln(shape+h)-sp.gammaln(shape)
                            -sp.gammaln(h+1)-(shape+h)*np.log(2))
                factor = comb(r-1-i, l)*sp.poch(n, l)*DL**(-l-1)*scale
                weights[l:] += factor*nb[:901-l]
        weights *= (j+1)/2**(j+2)*(2*DL)**r/factorial(r-1)
        series.append(weights)
    return np.array(series)


def pnz(m, receiver, mode):
    """Eqs. (31), (S1.4), (S1.69). Non-zero secrecy for the Table II geometry."""
    k = BASE.K
    users = user_atoms(k, m, receiver)
    if mode == "C-SC":
        # Shift the derivative onto the positive density of the eavesdropper.
        density = selected_density()
        result = []
        for a, c, v, p in users:
            decay = c+2*DL
            order = p+k-1+np.arange(901)
            ratios = []
            ratio = 0.
            for j in range(80+v, 0, -1):
                ratio = j/(decay+order-j-1+decay*ratio)
                if j <= 63+v:
                    ratios.append(ratio)
            moments = np.cumprod(ratios[::-1], axis=0)/(decay+order-1+decay*ratio)
            result.append(a*np.sum(density*moments[2+v:]))
        return fsum(result)
    terms = []
    for a, c, v, p in users:
        for b, e, u, q in eve_atoms(k, DL, mode):
            z, j, r = c+e, v+u, p+q
            diff = u*kernel(z, j-1, r) if u else 0
            diff -= e*kernel(z, j, r)+q*kernel(z, j, r+1)
            terms.append(a*b*diff)
    return fsum(terms)


@lru_cache(None)
def polynomial_weights(degree):
    """Eq. (S1.21). Exact moments of the interpolant on [0,1] in a cosine basis."""
    # Cosine polynomial T_j(2x-1) has moment 1/(1-j^2) for j even, zero otherwise.
    j = np.arange(degree+1)
    moments = np.zeros(degree+1)
    moments[::2] = 1/(1-j[::2]**2)
    weights = dct(moments, type=1)/degree
    weights[[0, -1]] *= .5
    return (1-np.cos(np.pi*j/degree))/2, weights


def group_means(index):
    """Eqs. (24), (38), (S2.62). Two groups, K=16, L=8 and d_E=1."""
    full = sum(comb(15, j)*kernel(1., i, 17, 96)/factorial(i-j)
               for i in range(8) for j in range(i+1))
    mrc = full-mean_gap(1., 2)
    # Equivalent two-pole form following (S2.62), with the survival primitive.
    r, weights = polynomial_weights(256)
    sc = weights @ selected_survival(np.minimum(r, .999999), 16, 1.,
                                    (3+index, 5-index))
    return mrc, sc


def mean_gap(d, sites):
    """Eq. (38), grouped mean ratio gap in Fig. S2.2."""
    return fsum(a*kernel(d, 8, 18+i, 80)
                for i, a in enumerate(coefficients(16, sites, 8, float(d))))


def norm_weights(k, terms):
    """Eqs. (29), (S1.94)–(S1.97). Backward ratios for the norm factor."""
    weights = np.empty(terms)
    r = 0.
    for j in range(2*terms, 0, -1):
        r = (k+j-1)/(k+2*j-1+KAPPA-j*r)
        if j <= terms:
            weights[j-1] = r
    return np.cumprod(weights)


@lru_cache(None)
def gross_rates(k):
    """Eqs. (28), (29), (S1.94)–(S1.97). P0, P1 upper rate and FC log term."""
    terms = 48001 if k <= 64 else (120001 if k <= 256 else 240001)
    w = norm_weights(k, terms)/log(2)
    # Merge the atoms having equal decay and denominator before summation.
    # Adjacent J orders share their backward ratios for every numerator power.
    def total(atoms):
        groups = {}
        for a, c, i, p in atoms:
            poly = groups.setdefault((c, p), np.zeros(12))
            poly[i] += a
        result = np.zeros(terms)
        for (c, p), poly in groups.items():
            order = np.arange(terms, dtype=float) + p+2
            ratio = 0.
            y = 0.
            for i in range(21, 0, -1):
                ratio = i/(c+order-i-1+c*ratio)
                if i <= len(poly)-1:
                    y = (y+poly[i])*ratio
            result += (poly[0]+y)/(c+order-1+c*ratio)
        return result@w

    eve = eve_atoms(k, FAR, 'FC')
    rates = []
    for m in (4, 3):
        users = user_atoms(k, m, 'MRC')
        rates.append(total(users+[(a*b, c+d, i+j, p+q) for a, c, i, p in users
                                  for b, d, j, q in eve]))
    # For Eq. (63) expand the FC CDF in the complement. The unit term
    # sums to E log2(1 + G/kappa) and the remaining tail vanishes at zero.
    full = np.exp(KAPPA)*sp.expn(np.arange(1,k+1),KAPPA).sum()/log(2)
    eve_log = full - w @ (1/np.arange(1,terms+1)) - total(eve)
    return *rates, eve_log
