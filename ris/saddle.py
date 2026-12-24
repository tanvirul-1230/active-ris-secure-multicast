"""Scalar saddles and the fourth-order expansion for the aligned profile."""
from functools import lru_cache
import math

import numpy as np
from scipy import special as sp
from scipy.optimize import root, brentq, minimize_scalar

from .parameters import P0, KAPPA
from .expansion import polynomial, half_moment


def marginal(b, k, m, delta, branches=2, interior=False):
    """Eqs. (S3.65), (S3.66). Retained finite-size marginal or interior coefficient."""
    b = np.atleast_1d(b)
    rate, tilt, s, x, h = batch_saddles(b, m, delta)
    det, scale, coeffs = polynomial(b, tilt, m, s, x, h, branches)
    amp, c1, c3, c0, c2, c4, c6 = coeffs
    if interior:
        return c0/amp + c1/(amp*s) - (scale/s)**2
    r = np.sqrt(k)*np.abs(s)/scale
    t = [half_moment(i, r, scale) for i in range(7)]
    result = np.exp(-k*rate)/np.sqrt(2*np.pi*det)*(
        amp*t[0]+(c1*t[1]+c3*t[3])/np.sqrt(k)
        +(c0*t[0]+c2*t[2]+c4*t[4]+c6*t[6])/k)
    return np.where(s>=0, result, 1-result)


def transform(tilt, m):
    """Eqs. (51), (S3.14)–(S3.17). Log transform and its row derivatives."""
    a, nu, lam, chi = tilt
    c = 1-1/m
    f = 1-c*nu
    g = 1-a-c*(lam**2+chi**2)/(4*f)
    h = np.sqrt(m*f*g*(1-nu))
    u = -lam/h
    z = (2-u)/4
    base = sp.hyp2f1(2., 2., 2.5, z)
    value = -np.log1p(-nu)-np.log(g)+np.log(base/3)
    dg = np.stack([-np.ones_like(g), -c*c*(lam**2+chi**2)/(4*f*f),
                   -c*lam/(2*f), -c*chi/(2*f)])
    du = -.5*dg/g
    du[1] += .5*(c/f+1/(1-nu))
    du *= u
    du[2] -= 1/h
    grad = -dg/g-.4*sp.hyp2f1(3., 3., 3.5, z)/base*du
    grad[1] += 1/(1-nu)
    return value, grad


def residual(b, m, delta, s, x):
    """Stationary equations (S3.18) for a scalar cap."""
    tilt = np.array([s*x*x, b*s, -2*s*x, np.zeros_like(x)])
    value, grad = transform(tilt, m)
    return grad[2]-x, b*(grad[1]+delta)-x*x, value, grad[1], tilt


@lru_cache(4096)
def saddle(b, m, delta):
    """Eqs. (S3.18), (S3.19). Return rate, tilt, s, x and tilted row energy."""
    x0 = np.sqrt(b*(1+delta))

    def equations(z):
        s, x = z
        return residual(b, m, delta, s, x)[:2]

    with np.errstate(invalid='ignore', divide='ignore'):
        for start in ((np.sqrt(P0/m)/x0-1)/(1-.65/m), 0, .25, 1, 3, 6, 12, 30):
            s, x = root(equations, [start, x0], tol=1e-10).x
            e, f, value, energy, tilt = residual(b, m, delta, s, x)
            if abs(x-x0)<.75*x0 and abs(e)+abs(f)<1e-9:
                return -value-s*b*delta, tilt, s, x, energy
    raise ArithmeticError(f"Scalar saddle did not converge at b={b}, M={m}")


def batch_saddles(b, m, delta):
    """Eqs. (S3.18), (S3.19). Batched Newton steps on the marginal knots."""
    x = np.sqrt(b*(1+delta))
    start = x.copy()
    s = (np.sqrt(P0/m)/x-1)/(1-.65/m)
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        for _ in range(8):
            a, c = residual(b, m, delta, s, x)[:2]
            if np.all(np.abs(a)+np.abs(c)<1e-12):
                break
            step = 2e-6
            u, v = residual(b, m, delta, s+step, x)[:2]
            p, q = residual(b, m, delta, s, x+step)[:2]
            det = (u-a)*(q-c)-(v-c)*(p-a)
            s -= step*(a*q-c*p)/det
            x -= step*(c*u-a*v)/det
        a, c, val, h, tilt = residual(b, m, delta, s, x)
        rate = -val-s*b*delta
    ok = (np.abs(x-start)<.75*start) & (np.abs(a)+np.abs(c)<1e-10)
    for i in np.flatnonzero(~ok):
        rate[i], tilt[:, i], s[i], x[i], h[i] = saddle(b[i], m, delta)
    return rate, tilt.T, s, x, h


def leading_cdf(b, k, m, delta, details=False):
    """Eqs. (S3.6), (S3.24), (S3.39). Scalar cap with two-branch MRC."""
    rate, tilt, s, x, h = saddle(b, m, delta)
    cov = []
    for i in range(4):
        step = 6e-5*(1+abs(tilt[i]))
        e = np.eye(4)[i]*step
        gradients = [transform(tilt+j*e, m)[1] for j in (-2, -1, 1, 2)]
        cov.append(np.array([1, -8, 8, -1])@gradients/(12*step))
    cov = np.array(cov)
    inv = np.linalg.inv((cov+cov.T)/2)
    tangent = np.array([[0, 0], [1, 0], [b/(2*x), 0], [0, 1]])
    hess = tangent.T@inv@tangent+np.diag([s*b*b/(2*x*x), 2*s])
    row = inv[2]@tangent
    radius = 1/(inv[2, 2]-row@np.linalg.solve(hess, row))
    det = np.linalg.det(cov)*np.linalg.det(hess)
    angular = 1+s*(1-b)-b*s/x**2*(1-(1-b*s)*(h-x*x))
    if details:
        return radius, det, angular
    return .5*np.exp(-k*rate)*np.sqrt(radius/det)*sp.erfcx(s*x*np.sqrt(2*k*radius))/angular


def stationary(m, delta, epsilon):
    """Eqs. (53), (56) and (60). Return the minimizing user threshold."""
    mu = P0/m/(1+delta)

    def slope(b):
        _, _, s, _, h = saddle(b, m, delta)
        t = 1/(1-b/2)
        return -2*s*(h+delta)+t+epsilon*t*t

    return brentq(slope, .02*mu, .99999*mu, xtol=1e-15), slope


@lru_cache(256)
def leading(k, m, delta, epsilon):
    """Eqs. (S3.8), (S3.56). Leading outage and cap for the sampling tilt."""
    mu = P0/m/(1+delta)
    top = (mu-KAPPA/k)/2
    d = epsilon*k

    def log_level(z):
        r = z*top
        prob = leading_cdf(2*r+KAPPA/k, k, m, delta)
        odds = r/(1-r)
        def mass(n):
            return odds**3*sum(math.comb(n,j)*d**(3-j)/math.factorial(3-j)
                               for j in range(4))
        density = (d/(1-r)**2*mass(k-1)+(k-1)/(1-r)*mass(k-2))
        return (np.log(-np.expm1(m*np.log1p(-prob)))+np.log(density)
                -d*odds+(k-1)*np.log1p(-r))

    z = minimize_scalar(lambda u: -log_level(u), bounds=(.005,.999999),
                        method="bounded", options={"xatol":1e-9}).x
    if z > .9987:
        return np.nan, mu  # No interior maximum for the leading approximation.
    h = .0006
    second = np.dot([-1,16,-30,16,-1], [log_level(z+j*h) for j in range(-2,3)])/(12*h*h)
    return np.exp(log_level(z))*top*np.sqrt(-2*np.pi/second), 2*z*top+KAPPA/k


@lru_cache(192)
def corrected(k, m, delta, epsilon):
    """Eqs. (S3.66), (S3.80), (S3.163)–(S3.165). First relative correction."""
    first = leading(k, m, delta, epsilon)[0]
    if not np.isfinite(first):
        return np.nan
    b, slope = stationary(m, delta, epsilon)
    _, _, s, x, _ = saddle(b, m, delta)
    radius = leading_cdf(b, k, m, delta, True)[0]
    cp = marginal([b], k, m, delta, interior=True)[0]
    dp = cp+1/(4*s*s*x*x*radius)
    z = KAPPA/2*(1/(1-b/2)+epsilon/(1-b/2)**2)
    dg = z+z*z/2
    grid = np.arange(-5, 6)
    step = .002*b
    poly = np.polynomial.polynomial.polyfit(grid, [slope(b+i*step) for i in grid], 8)
    # Differentiate in r=b/2, the variable of the outer saddle.
    h, third, fourth = [poly[i]*math.factorial(i)*(2/step)**i for i in (1,2,3)]
    laplace = -fourth/(8*h**2)+5*third**2/(24*h**3)
    return first*(1+(dp+dg+laplace)/k)
