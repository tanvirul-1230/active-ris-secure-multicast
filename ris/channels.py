"""Channel draws, effective receivers and rare-event changes of measure."""
import numpy as np
from scipy.special import logsumexp

from .laws import fc, gap
from .parameters import DL, FAR, KAPPA, P0
from .saddle import saddle, transform


def cn(rng, *shape):
    """Eq. (3), independent unit-variance circular normal entries."""
    return rng.standard_normal((*shape,2)).view(np.complex128)[...,0]*np.sqrt(.5)


def adj(a):
    return a.conj().swapaxes(-1,-2)


def power(a):
    return np.sum(a.real**2+a.imag**2, axis=-1)


def direction(g, users, profile):
    """Eqs. (6), (13), (S3.1). Unit incident direction and source norm."""
    norm = power(g)
    if profile == 'P0':
        wave = g
    else:
        target = users[:,0,0] if profile=='P1' else users[:,:,0].sum(1)
        wave = abs(g)*target.conj()/abs(target)
    return wave/np.sqrt(norm[:,None]), norm


def user_ratios(h, u, d=DL, weights=None, selection=False):
    """Eqs. (4), (7)–(9). MRC with optional estimated weights, or SCS."""
    x = np.einsum('bmak,bk->bma', h, u)
    if selection:
        return np.max(abs(x)**2/(power(h)+d), axis=2)
    w = x if weights is None else weights
    hhw = np.einsum('bmak,bma->bmk', h.conj(), w)
    return abs((w.conj()*x).sum(-1))**2/(power(hhw)+d*power(w))


def quadratic(x, cov):
    """Eq. (11). Optimum combining for a batch of desired column vectors."""
    return np.sum(x.conj()*np.linalg.solve(cov,x[...,None])[...,0], axis=-1).real


def receivers(h, u, d, groups=(2,2), local=False):
    """Eqs. (4), (10), (11), (32)–(35). Fuse projected signals and joint noise."""
    x = np.einsum('blk,bk->bl',h,u)
    cov = h@adj(h)+d*np.eye(h.shape[1])
    result = {'FC':quadratic(x,cov)}
    if not groups:
        return result
    matched = np.zeros((*x.shape,len(groups)),complex)
    selected = np.zeros_like(matched)
    whitened = np.zeros_like(matched)
    site_mrc = []
    start = 0
    for j, size in enumerate(groups):
        sl = slice(start,start+size)
        z, block = x[:,sl], cov[:,sl,sl]
        matched[:,sl,j] = z
        selected[np.arange(len(x)), start+abs(z).argmax(1), j] = 1
        denom = np.einsum('bi,bij,bj->b', z.conj(), block, z).real
        site_mrc.append(power(z)**2/denom)
        if local:
            whitened[:,sl,j] = np.linalg.solve(block,z[...,None])[...,0]
        start += size

    def fuse(w):
        return quadratic((adj(w)@x[...,None])[...,0],adj(w)@cov@w)

    result['NC-SC'] = (abs(x)**2/cov.diagonal(axis1=1,axis2=2).real).max(1)
    result['NC-MRC'] = np.max(site_mrc, axis=0)
    result['C-MRC'] = fuse(matched)
    result['C-SC'] = fuse(selected)
    if local:
        result['Local whitening'] = fuse(whitened)
    return result


def threshold(beta, norm, rate=1.):
    """Eqs. (14)–(16), (S4.1). Ratio at which the secrecy constraint binds."""
    theta = 2**rate
    return np.maximum(0., (beta-KAPPA*(theta-1)/norm)/theta)


def rate_score(beta, norm, eve):
    """Eq. (17). Per-block positive rate in bit/s/Hz."""
    return np.maximum(0.,np.log2((KAPPA+norm*beta)/(KAPPA+norm*eve)))


def draw_users(rng, count, k, m, profile='P2', d=DL):
    """Eqs. (3), (7), (13). Draw normalized channels and form all user ratios."""
    g = cn(rng,count,k)
    h = cn(rng,count,m,2,k)
    u, norm = direction(g,h,profile)
    return user_ratios(h,u,d), norm


def chunks(count, k, rows=8):
    """Bound the number of complex coefficients resident at once."""
    limit = max(8,min(1024, 600000//(rows*k)))
    for first in range(0,count,limit):
        yield min(limit,count-first)


def nominal(rng, count, k, m=4, profile='P2', d=DL):
    """Eqs. (3), (7)–(9). Batch the raw two-hop simulation."""
    samples = [draw_users(rng,n,k,m,profile,d) for n in chunks(count,k,2*m)]
    return tuple(np.concatenate(z) for z in zip(*samples))


def tilted_batch(rng, n, k, m, d, tilt, branches, tag_only):
    """Eqs. (S3.16)–(S3.18), (S3.27), (S3.93). Tagged-row sampling on SM pp. 100–103."""
    # Generate the first-hop magnitudes and the aligned sum of first branches.
    a, nu, lam, _ = tilt
    psi = transform(tilt,m)[0]
    c = 1-1/m
    f = 1-c*nu
    gr = 1-a-c*lam*lam/(4*f)
    hr = (1-nu)/f
    radii = np.empty((2,n*k))
    filled = 0
    while filled < n*k:
        size = int((n*k-filled)*1.25)+8
        r, t = np.sqrt(rng.exponential(size=(2,size)))
        r, t = r/np.sqrt(gr), t/np.sqrt(hr)
        accept = np.log(rng.random(size)) < lam*r*t/(np.sqrt(m)*f)
        take = min(n*k-filled, int(accept.sum()))
        radii[:,filled:filled+take] = r[accept][:take], t[accept][:take]
        filled += take
    r, t = radii.reshape(2,n,1,k)
    norm = np.sum(r*r, axis=-1)
    tag = (t/np.sqrt(m)+c*lam*r/2)/f + np.sqrt(c/f)*cn(rng,n,1,k)
    h = tag
    if not tag_only:
        residual = cn(rng,n,m-1,k)
        residual += (np.sqrt(m)*t-tag)/(m-1)-residual.mean(1, keepdims=True)
        h = np.concatenate((tag,residual),axis=1)
    energy = power(h)
    projection = np.sum(r*h,axis=-1)
    desired = abs(projection)**2/norm
    orthogonal = np.maximum(energy-desired,0.)
    if branches == 2:
        # Rotate the independent second branch into desired and orthogonal parts.
        extra = rng.exponential(size=desired.shape)
        fraction = desired/(desired+extra)
        orthogonal = (abs(np.sqrt(fraction*orthogonal)+np.sqrt(1-fraction)
                          *cn(rng,*desired.shape))**2
                      +(1-fraction)*rng.gamma(k-2,size=desired.shape))
        desired += extra
    beta = desired/(desired+orthogonal+d)
    log_weight = k*psi-a*norm-nu*energy-lam*projection.real
    weight = np.exp(-logsumexp(-log_weight, axis=1))*h.shape[1]
    return beta, norm[:,0], weight


def tilted(rng, count, k, m, d, cap, branches=2, tag_only=False):
    """Eqs. (S3.16)–(S3.18). Symmetric mixture over the tagged user."""
    mu = P0/m/(1+d/k)
    tilt = saddle(cap, m, d/k)[1] if cap < .999999*mu else np.zeros(4)
    draws = [tilted_batch(rng,n,k,m,d,tilt,branches,tag_only)
             for n in chunks(count,k,1 if tag_only else m)]
    return tuple(np.concatenate(z) for z in zip(*draws))


def shifted_pair(rng, count, k, cut, shift):
    """Eq. (S3.93), pair shift in Table S4.6. Score the first two rows together."""
    scores = []
    scale = 1-.055*shift
    for n in chunks(count,k):
        g = cn(rng,n,k)
        h = cn(rng,n,4,2,k)
        common = h[:,:,0].mean(1,keepdims=True).copy()
        h[:,:,0] += (np.sqrt(scale)-1)*common
        u, _ = direction(g,h,'P2')
        h[:,:,0] += shift*np.array([-1,-1,1,1])[None,:,None]*u[:,None,:].conj()
        xi = np.einsum('bmk,bk->bm',h[:,:,0]-np.sqrt(scale)*common,u)
        w = np.exp(k*np.log(scale)+4*power(common[:,0])*(1-scale)
                   +4*shift**2+4*shift*xi[:,:2].sum(1).real)
        scores.append(w*(user_ratios(h,u)[:,:2].max(1)<cut))
    return np.concatenate(scores)


def weak_row_shift(rng, h, u):
    """Eq. (S3.93), SM Sec. S4-I. Balance four tagged normal shifts with nominal draws."""
    n = len(h)
    mu = np.einsum('bk,bk->b',h[:,:,0].mean(1),u).real
    shift = .55*mu
    displacement = np.repeat((shift/3)[:,None],4,axis=1)
    displacement[np.arange(n),rng.integers(4,size=n)] = -shift
    displacement[rng.random(n)<.25] = 0
    shifted = h.copy()
    shifted[:,:,0] += displacement[:,:,None]*u[:,None,:].conj()
    xi = np.einsum('bmk,bk->bm',shifted[:,:,0],u).real-mu[:,None]
    log_ratio = -4/3*shift[:,None]*(2*xi+shift[:,None])
    return shifted, 1/(.25+.75*np.exp(log_ratio).mean(1))


def critical_draws(rng, count, antennas):
    """Eqs. (11), (13), (S4.13)–(S4.15). Reuse channel products across 80 correlations."""
    k = 4096
    owner = np.arange(antennas)%4
    rho = np.linspace(.2,.99,80)
    rates = np.arange(9)/4
    hits = np.zeros((len(rho),len(rates)))
    for n in chunks(count,k,8+antennas):
        g = cn(rng,n,k)
        h = cn(rng,n,4,2,k)
        e = cn(rng,n,antennas,k)
        u, norm = direction(g,h,'P2')
        b = user_ratios(h,u).min(1)
        f = h[:,owner,0]
        ff, fe, ee = f@adj(f), f@adj(e), e@adj(e)
        xf = np.einsum('blk,bk->bl',f,u)
        xe = np.einsum('blk,bk->bl',e,u)
        for j,r in enumerate(rho):
            c = np.sqrt(1-r*r)
            cov = r*r*ff+r*c*(fe+adj(fe))+c*c*ee+FAR*np.eye(antennas)
            y = quadratic(r*xf+c*xe,cov)
            hits[j] += (norm[:,None]*(b[:,None]-2**rates*y[:,None])
                        < KAPPA*(2**rates-1)).sum(0)
    values = []
    for prob in (hits/count).T:
        above = np.flatnonzero(prob>.5)
        if not len(above):
            values.append(np.nan)
        else:
            j = above[0]
            values.append(np.interp(.5,prob[max(0,j-1):j+1],rho[max(0,j-1):j+1]))
    return rates, np.array(values)
