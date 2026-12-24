"""Fourth-order local transform and Gaussian polynomial contractions."""
import itertools
import math
from functools import lru_cache

import numpy as np
from scipy import special as sp


class Jet:
    """Ordinary Taylor coefficients through degree four, Eqs. (S3.62)–(S3.63)."""

    def __init__(self, *coefficients):
        self.a = list(coefficients)+[0]*(5-len(coefficients))

    def __add__(self, other):
        if not isinstance(other, Jet):
            other = Jet(other)
        return Jet(*(x+y for x, y in zip(self.a, other.a)))

    __radd__ = __add__

    def __neg__(self):
        return Jet(*(-x for x in self.a))

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        if not isinstance(other, Jet):
            return Jet(*(x*other for x in self.a))
        return Jet(*(sum(self.a[i]*other.a[j-i] for i in range(j+1)) for j in range(5)))

    __rmul__ = __mul__

    def compose(self, coefficients):
        x = Jet(0, *self.a[1:])
        value = Jet(coefficients[-1])
        for a in coefficients[-2::-1]:
            value = x*value+a
        return value

    def __pow__(self, exponent):
        return self.compose([math.prod(exponent-j for j in range(i))/math.factorial(i)
                             *self.a[0]**(exponent-i) for i in range(5)])

    def log(self):
        return self.compose([np.log(self.a[0])]+[(-1)**(i+1)/i*self.a[0]**(-i)
                                                 for i in range(1,5)])

    def hypergeometric(self):
        """Eq. (51). Shift both numerator parameters at each differentiation."""
        return self.compose([sp.hyp2f1(2+i, 2+i, 2.5+i, self.a[0])*sp.poch(2,i)**2
                             /sp.poch(2.5,i)/math.factorial(i) for i in range(5)])


@lru_cache(None)
def directions(n):
    """Eq. (S3.63). Recover symmetric mixed derivatives from directional coefficients."""
    ids = list(itertools.combinations_with_replacement(range(4), n))
    powers = np.eye(4)[ids].sum(1)
    grid = powers/n
    inverse = np.linalg.inv(np.prod(grid[:, None, :]**powers[None, :, :], axis=2))
    lookup = {v:i for i,v in enumerate(ids)}
    index = [lookup[tuple(sorted(v))] for v in itertools.product(range(4), repeat=n)]
    return grid.T, inverse*sp.factorial(powers).prod(1)[:, None], np.array(index).reshape((4,)*n)


def tensors(tilt, m, b, h, x, s):
    """Eqs. (S3.16), (S3.60)–(S3.63). Hessian, tensors and amplitude derivatives."""
    basis = np.hstack([directions(i)[0] for i in range(2,5)])
    a, v, lam, chi = [Jet(tilt[:, i, None], basis[i]) for i in range(4)]
    c = 1-1/m
    f = 1-v*c
    g = 1-a-(lam*lam+chi*chi)*c*.25*f**(-1)
    arg = ((1-v)*g*f)**(-.5)*lam*(.25/np.sqrt(m))+.5
    log_transform = arg.hypergeometric().log()-((1-v)*g).log()

    energy, real, imag, multiplier = [Jet(z[:, None], basis[i])
                                      for i, z in enumerate((h, x, 0*x, s))]
    p = real*real+imag*imag
    u = multiplier*b[:, None]
    amp = (1+multiplier-u-u*(1-(1-u)*(energy-p))*p**(-1))**(-1)

    def tensor(jet, n):
        grid, inv, index = directions(n)
        first = sum(directions(i)[0].shape[1] for i in range(2,n))
        return (jet.a[n][:, first:first+grid.shape[1]]@inv.T)[:, index]

    grad = amp.a[1][:, :4]@np.linalg.inv(basis[:, :4])
    return (tensor(log_transform, 2), tensor(log_transform, 3), tensor(log_transform, 4),
            amp.a[0][:, 0], grad, tensor(amp, 2))


def polynomial(b, tilt, m, s, x, h, branches):
    """Eqs. (S3.61)–(S3.65). Contract the Taylor polynomial with covariance -H^{-1}."""
    cov, third, fourth, amp, grad, dd = tensors(tilt, m, b, h, x, s)
    n = len(b)
    p, u = x*x, b*s
    if branches == 1:
        amp[:] = 1
        grad[:] = dd[:] = 0
        a1 = amp/12
    else:
        a1 = (-u/p*amp**2 + 2*(-u+u*u/2+(h-p)*u*(1-u)**2)/p**2*amp**3 + amp/12)

    hess = np.zeros((n,8,8))
    hess[:, :4, :4] = cov
    for i in range(1,4):
        hess[:,i,i+3] = hess[:,i+3,i] = -1
    hess[:,7,4] = hess[:,4,7] = b
    hess[:,7,5] = hess[:,5,7] = -2*x
    hess[:,5,5] = hess[:,6,6] = -2*s
    B = -np.linalg.inv(hess)
    T = np.zeros((n,8,8,8))
    T[:, :4, :4, :4] = third
    for i in (5,6):
        T[:,7,i,i] = T[:,i,7,i] = T[:,i,i,7] = -2

    # w is the displacement per unit of the one-sided moment variable.
    w = -np.where(s>=0,1,-1)[:,None]*B[:,:,7]
    e = np.einsum
    trace = e('nijk,njk->ni', T, B)
    tw = e('nijk,nk->nij', T, w)
    ww = e('nij,nj->ni', tw, w)
    p1 = e('ni,ni->n', trace, w)/2
    p3 = e('ni,ni->n', ww, w)/6
    z, y = B[:, :4, :4], w[:, :4]
    F = e('nijkl,nkl->nij', fourth, z)
    Fww = e('nijkl,nk,nl->nij', fourth, y, y)
    L = e('nij,njk->nik', tw, B)
    R = e('nijk,nkl->nijl', T, B)
    S = e('nijl,njm->niml', R, B)
    norm = e('niml,niq,nqml->n', S, B, T, optimize=True)

    def dot(a, c):
        return e('ni,nij,nj->n', a, B, c)

    G = np.zeros_like(w)
    G[:,4:] = grad
    g = e('ni,ni->n', G, w)
    c0 = (a1 + e('nij,nij->n', dd, B[:,4:,4:])/2 + dot(G, trace)/2
          + amp*(e('nij,nij->n', F, z)/8 + dot(trace, trace)/8 + norm/12))
    c2 = (e('nij,ni,nj->n', dd, w[:,4:], w[:,4:])/2 + g*p1 + dot(G, ww)/2
          + amp*(e('nij,ni,nj->n', F, y, y)/4 + p1**2/2 + dot(trace, ww)/4
                 + e('nij,nji->n', L, L)/4))
    c4 = g*p3 + amp*(e('nij,ni,nj->n', Fww, y, y)/24 + p1*p3 + dot(ww, ww)/8)
    c6 = amp*p3*p3/2
    return np.abs(np.linalg.det(hess)), np.sqrt(-B[:,7,7]), (amp, g+amp*p1, amp*p3, c0, c2, c4, c6)


def half_moment(i, r, scale):
    """Eq. (S3.65). Scaled one-sided moments, using the large-r tail beyond 24."""
    v = np.minimum(r, 24)
    value = sp.pbdv(-i-1, v)[0]*np.exp(v*v/4)*math.factorial(i)/scale**(i+1)
    large = r>24
    if np.any(large):
        a = r[large]
        expansion = sum((-1)**j*sp.poch(i+1, 2*j)/(math.factorial(j)*2**j*a**(2*j))
                        for j in range(9))
        value[large] = math.factorial(i)/(a*scale[large])**(i+1)*expansion
    return value
