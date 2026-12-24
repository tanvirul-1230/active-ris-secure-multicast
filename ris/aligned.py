"""Finite-size P2 predictions, joint exponents and element-count tests."""
import math
from functools import lru_cache

import numpy as np
from scipy import special as sp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

from .laws import fc, gap, gross_rates
from .parameters import BASE, DL, FAR, KAPPA, P0
from .saddle import leading_cdf, marginal, stationary


def covariance(m, delta):
    """Eqs. (58), (S3.78). Diagonal component and pair correlation."""
    q, d = P0/m, 1+delta
    a = (2*q+q*q/d**2-4*q*q/d)/d**2
    c = (2*q/m-5*q*q+2*q*q/(m*d))/d**2
    return a, c/(a+c)


@lru_cache(16)
def copula(rho, dim, lower):
    """Eqs. (57), (S3.78)–(S3.79). Diagonal normal probabilities to 1e-13."""
    # Expand the normal CDF, then square once for a pair, twice for four users.
    radius = .95/dim
    q = rho/(1-rho)
    v = abs(q)/radius
    bound = sum(math.comb(dim,i)*(radius/np.pi)**(.5*i)*math.gamma((i+1)/2)
                /np.sqrt(np.pi)/(1-dim*radius)**((i+1)/2) for i in range(dim+1))/(1-v)
    terms = math.ceil(math.log(1e-13/bound)/math.log(v))-1
    if terms > (26 if lower else 62 if dim == 4 else 58):
        raise ArithmeticError("Copula series exceeds the cap in Table S4.6")
    z = np.linspace(-7, 6 if lower else 1.8 if dim == 4 else 3.5, 1001)
    a = (z if lower else -z)/np.sqrt(1-rho)
    u = np.empty((2*terms+1, len(z)))
    u[0] = sp.ndtr(a)
    u[1] = np.exp(-.5*a*a)/np.sqrt(2*np.pi)
    for j in range(2,len(u)):
        u[j] = (-a*u[j-1]-(j-2)*u[j-2]/(j-1))/j
    for _ in range(2 if dim == 4 else 1):
        u = np.array([np.einsum('ij,ij->j', u[:j+1], u[j::-1]) for j in range(len(u))])
    j = np.arange(1, terms+1)
    tail = (sp.factorial2(2*j-1)*q**j)@u[2::2]
    y = u[0]+tail if lower else -np.expm1(dim*sp.log_ndtr(a))-tail
    p = sp.ndtr(z)
    spline = PchipInterpolator(p, y)

    def evaluate(x):
        inside = spline(np.clip(x, p[0], p[-1]))
        return np.where(x<p[0], y[0]*(x/p[0]),
                        np.where(x>p[-1], 1-(1-y[-1])*((1-x)/(1-p[-1])), inside))

    return evaluate


@lru_cache(256)
def norm_atoms(k, intervals):
    """Eq. (S3.67). Conditional means of 1/G and exact gamma masses."""
    grid = np.linspace(max(.01, k-17*np.sqrt(k)), k+15*np.sqrt(k)+80, intervals+1)
    edges = np.r_[0., grid, np.inf]

    def mass(n):
        return np.where(edges[1:] < n, np.diff(sp.gammainc(n, edges)),
                        -np.diff(sp.gammaincc(n, edges)))

    w = mass(k)
    keep = w>1e-200
    return mass(k-1)[keep]/((k-1)*w[keep]), w[keep]


@lru_cache(48)
def atoms(k, m, delta, branches, resolution):
    """Eqs. (S3.65)–(S3.67). Score masses with the b^A continuation of Supplement S3-III."""
    knots, cells, intervals = resolution
    mu = P0/m/(1+delta)
    if branches == 1:
        lo, hi = .05, min(1.38, 1+5/np.sqrt(k))
    else:
        lo, hi = .14, min(2.6, np.sqrt(.94/mu), 1+6*np.sqrt(m/k))
    x = np.linspace(lo, hi, knots)**2
    y = marginal(x*mu, k, m, delta, branches)
    keep = y >= 1e-270
    x, y = x[keep], y[keep]
    edge = np.linspace(0, hi**2, cells+1)
    interp = PchipInterpolator(np.log(x), np.log(y))
    p = np.exp(interp(np.log(np.maximum(edge, x[0]))))
    small = edge<x[0]
    p[small] = y[0]*(edge[small]/x[0])**branches
    p[-1] = 1.
    if not np.isfinite(p).all() or np.min(np.diff(p)) < -1e-12:
        raise ArithmeticError(f"Nonmonotone marginal at K={k}, M={m}")
    return mu*(edge[1:]+edge[:-1])/2, p, *norm_atoms(k, intervals)


def correlated_law(k, rho):
    """Eq. (S4.12). Noncentral Poisson and negative-binomial count mixture."""
    r = rho*rho
    mean = r*(P0*(k-1)+4)/(1-r)
    cap = int(mean+12*np.sqrt(mean+1)+40)
    grid = np.linspace(0, 1, 1601)[:-1]**2*.9
    t = grid/(1-grid)/(1-r)
    # P(Pois + NB <= 3+J). Use the survival of J as a weight for each count.
    n = np.arange(4+cap)
    weights = np.ones(len(n))
    weights[4:] = sp.gammainc(n[4:]-3, mean)
    a = np.exp(sp.xlogy(n, (FAR*t)[:,None])-FAR*t[:,None]-sp.gammaln(n+1))
    b = np.exp(sp.gammaln(k-1+n)-sp.gammaln(k-1)-sp.gammaln(n+1)
               +sp.xlogy(n,t[:,None])-(k-1+n)*np.log1p(t[:,None]))
    y = np.array([np.convolve(u,v)[:len(n)]@weights for u,v in zip(a,b)])
    return grid, y


def average_scores(b, inverse, w, k, d, theta, rho=None, with_gap=False):
    """Eqs. (14), (24), (37), (S3.67), (S4.12), averaged over the norm atoms."""
    table = correlated_law(k, rho) if rho is not None else None
    offset = KAPPA*(theta-1)*inverse
    y, differences = [], []
    for scores in np.array_split(b, max(1,len(b)//512)):
        r = np.maximum(0., (scores[:, None]-offset)/theta)
        y.append((fc(r,k,d) if table is None else np.interp(r,*table))@w)
        if with_gap:
            differences.append(gap(r,k,d)@w)
    return np.concatenate(y), np.concatenate(differences) if with_gap else None


@lru_cache(256)
def prediction(k, rate=1., rho=None, two=False):
    """Eqs. (55)–(58), (S3.67). Average joint probabilities before taking ratios."""
    m, branches = (2, 1) if two else (4, 2)
    delta = 1. if two else DL/k
    resolution = (190,4096,144) if two else (150,8192,256)
    b, p, g, w = atoms(k, m, delta, branches, resolution)
    corr = covariance(m, delta)[1]
    union = copula(corr, m, False)(p)
    y, diff = average_scores(b, g, w, k, k*delta, 2**rate, rho, two)
    joint = np.diff(union)@y
    if two:
        return {'Ratio': joint/(joint-np.diff(union)@diff)}
    if rho is not None:
        return {'Multicast': joint}
    po = np.diff(p)@y
    pair = copula(corr, 2, True)
    return {'Multicast': joint, 'Union': m*po, 'Independent': -np.expm1(m*np.log1p(-po)),
            'Constant': pair(po)/po**2, 'Common': np.diff(pair(p))@y/po**2}


def effective_users(k, m=4):
    """Supplement S4, surface sounding. Number of users with the coherence of noisy P2 phases."""
    b = KAPPA*(1+DL/k)
    upper = [sp.gammaincc(s,b)*sp.gamma(s) for s in (1.5,.5)]
    return m*np.pi/4*np.exp(-2*b)/(upper[0]-b*upper[1])**2


def outage(k, m=4, site=FAR, noisy=False):
    """Eq. (57) at the common threshold, exact cascades or one noisy pilot per element."""
    share = effective_users(k,m) if noisy else m
    b, p, g, w = atoms(k, share, DL/k, 2, (150,8192,256))
    union = copula(covariance(share,DL/k)[1], m, False)(p)
    return np.diff(union)@average_scores(b, g, w, k, site, 2)[0]


@lru_cache(None)
def loss_limit():
    """Eq. (60), reciprocal of the asymptotic C-MRC to FC ratio."""
    b, _ = stationary(2, 1., 1.)
    return (1-b/4)**-2


@lru_cache(512)
def union_value(k, m, fine=True):
    """Eqs. (62), (S3.67). Union prediction for Fig. S4.6."""
    resolution = (118,6144,160) if fine else (44,1280,60)
    b, p, g, w = atoms(k, m, DL/k, 2, resolution)
    return m*(np.diff(p)@average_scores(b,g,w,k,DL,2)[0])


@lru_cache(None)
def crossing(m, target):
    """Eq. (62). Find adjacent integer sizes with opposite union decisions."""
    lo, hi = 16*m, 100*m
    while hi-lo>1:
        mid = (lo+hi)//2
        if union_value(mid,m,False) <= target:
            hi = mid
        else:
            lo = mid
    while union_value(hi,m)>target:
        hi += 1
    while union_value(hi-1,m)<=target:
        hi -= 1
    return hi


@lru_cache(None)
def exponent_kernel():
    """Eqs. (51), (52). Minimize on a logarithmic mesh with parabolic refinement."""
    y = np.exp(np.linspace(np.log(1e-6),np.log(1e5),50001))
    base = np.log(sp.hyp2f1(2, 2, 2.5, (1-y)/2)/3)
    log_k = np.linspace(np.log(1e-6),np.log(1e5),3000)
    # The optimal index decreases as k rises. Binary search the sampled minimum.
    k = np.exp(log_k)
    lo, hi = np.ones(len(k),int), np.full(len(k),len(y)-2)
    def objective(j):
        return np.log1p(k*y[j]**2)+base[j]
    for _ in range(16):
        j = (lo+hi)//2
        right = objective(j)>objective(j+1)
        lo, hi = np.where(right, j+1, lo), np.where(right, hi, j)
    a, b, c = [objective(lo+j) for j in (-1,0,1)]
    return CubicSpline(log_k, -b+(a-c)**2/(8*(a-2*b+c)))


@lru_cache(None)
def user_exponent(m, j, b):
    """Eq. (54). The inner maximum is common to every site load."""
    nu = sp.expit(np.linspace(-14,5,3000))
    ratio = m/j
    k = (1-nu)*((ratio-1)*(1-b)+ratio*b/nu)
    value = np.max(j*(np.log1p(-nu)-nu)+exponent_kernel()(np.log(k)))
    return max(0., value)


@lru_cache(None)
def margin(m, zeta):
    """Eqs. (54), (56), (59). Exponent margin at delta=1."""
    theta, eps = (1/(2*zeta),0.) if zeta<.5 else (1.,2*zeta-1)

    def exponent(j):
        def objective(b):
            return user_exponent(m,j,b)-np.log1p(-b/theta)+eps*b/(theta-b)
        b = np.linspace(1e-7, P0/m/2, 60)
        idx = np.argmin([objective(x) for x in b])
        bounds = b[max(0, idx-1)], b[min(59, idx+1)]
        best = minimize_scalar(objective,bounds=bounds,method='bounded',options={'xatol':1e-10})
        return min(best.fun, objective(b[-1]))
    return 2-exponent(2)/exponent(1)


def envelope(a, nu, u, m, delta=None):
    """Eqs. (S3.68)–(S3.69), with the finite-size alternative of Supplement S3-III-B."""
    f = 1-(1-1/m)*nu
    g = 1-a-(1-1/m)*u*u/(4*f)
    z = .5-u/(4*np.sqrt(m)*f*np.sqrt(np.maximum(g*(1-nu)/f,1e-18)))
    base = sp.hyp2f1(2,2,2.5,z)/3
    value = base/((1-nu)**2*g)*np.exp(a-2*nu if delta is None else nu*delta)
    valid = (g>0) & (nu<1) & ((z>=0) if delta is None else True)
    return np.where(u==0, 1., np.where(valid,value,np.inf))


@lru_cache(None)
def sizing_bound(k, m=4):
    """Eq. (S3.70). Return M U_K, retaining values above one as in Fig. 5."""
    y = np.arange(1,61)
    z = y/(1-y/851)
    sf = np.minimum(1., np.exp(-y*850/851)*sum(z**i/math.factorial(i) for i in range(4)))
    lam = np.sqrt(2*y*(851+2*k)/(k*(k+851))+.0324*(852+2.054*k)/k**2)
    u = np.arange(21)[:,None]/20
    a = u*lam/2
    v = np.maximum(envelope(a,0,u,m), envelope(a,a/2,u,m))
    return m*(np.exp(-k*(np.log(2)-.5))+sf[-1]-np.diff(np.r_[1,sf])@(v.min(0)**k))


@lru_cache(None)
def finite_bound(k, de):
    """SM Sec. S3-III-C, Eqs. (S3.68)–(S3.70). The 220-cell bound in Fig. S4.3."""
    delta = DL/k
    r = np.arange(1,221)*.5/(k+de)
    sf = fc(r,k,de)
    u = np.arange(41)[:,None]/40
    a = u*np.sqrt((2*r+2*KAPPA/k)*(delta+2))/2
    v = envelope(a,a/(delta+2),u,4,delta)
    return min(1., -4*np.diff(np.r_[1,sf])@(v.min(0)**k)+sf[-1]+np.exp(-k*(np.log(2)-.5)))


@lru_cache(None)
def weakest_median(k, users=4):
    """Remark S3.1. Median of the weakest of the equal user ratios."""
    mu = P0/users/(1+DL/k)
    return brentq(lambda b: leading_cdf(b,k,users,DL/k)-(1-2**(-1/users)), .1*mu,mu,xtol=1e-16)


def rates(k):
    """Eqs. (63), (S3.9), (S3.162). Gross P0, P1 bound, P2 median and mean rates."""
    mu = P0/4/(1+DL/k)
    a = covariance(4, DL/k)[0]
    mean = mu-np.sqrt(a/k)*3*(1+2*np.arcsin(1/3)/np.pi)/(2*np.sqrt(np.pi))
    median = weakest_median(k)
    fixed, p1, eve = gross_rates(k)
    def rate(b):
        z = KAPPA/b
        return np.exp(z)*sp.expn(np.arange(1,k+1),z).sum()/np.log(2)-eve
    return {'P0':fixed, 'P1':p1, 'P2':rate(median), 'mean':rate(mean)}


def net(k, profile, t, gross):
    """Eq. (18), charged rate including the sounding duration."""
    return gross*np.maximum(0,1-(BASE.pilots+(0 if profile=="P0" else k))/t)


def crossover(k, p0, p2):
    """Eqs. (64), (S4.2). Block length where the two profile rates coincide."""
    return BASE.pilots+k*p2/(p2-p0)


def critical(antennas, rate, k=4096):
    """Eq. (S4.16). Correlation at which the outage of four users equals one half."""
    copies = max(1, antennas//4)
    q = P0/4
    c = (weakest_median(k)-KAPPA*(2**np.asarray(rate,float)-1)/k)/2**np.asarray(rate,float)
    square = (c*(1+FAR/k)-antennas/k)/(antennas*q*(1-1/k)-c*(copies-1))
    return np.sqrt(square)


def critical_limit(antennas, rate, delta, epsilon):
    """Eqs. (65), (S4.15). Critical correlation for infinitely many elements."""
    copies = max(1, antennas//4)
    return np.sqrt((1+epsilon)/(antennas*2**rate*(1+delta)-(copies-1)))
