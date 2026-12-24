"""Phase designs for Table S4.1."""
import numpy as np
from . import channels as ch
from .laws import fc
from .parameters import DL, FAR, KAPPA


def objective(a, cov, phase, gamma):
    """Eq. (7) and SM p. 65. Smooth minimum of log ratios and angle gradient."""
    x = np.einsum('bmak,bk->bma',a,phase)
    y = np.einsum('bmij,bmj->bmi',cov,x)
    energy = ch.power(x)
    denom = (x.conj()*y).sum(-1).real
    log_beta = np.log(energy**2/denom)
    worst = log_beta.min(1)
    weights = np.exp(gamma*(worst[:,None]-log_beta))
    value = worst-np.log(weights.sum(1))/gamma
    weights /= weights.sum(1,keepdims=True)
    z = weights[...,None]*(4*x/energy[...,None]-2*y/denom[...,None])
    gradient = (phase.conj()*np.einsum('bmak,bma->bk',a.conj(),z)).imag
    return value, np.exp(worst), gradient


def ascent(a, cov, phase):
    """Eq. (7), numerical phase comparison on SM p. 65, six stages and 560 steps."""
    best = np.zeros(len(a))
    for stage, steps in enumerate((50,60,80,100,120,150),1):
        gamma = 4**stage
        value, score, grad = objective(a,cov,phase,gamma)
        best = np.maximum(best,score)
        step = np.ones(len(a))
        for i in range(steps):
            norm = ch.power(grad)
            if i == 0:
                step = np.minimum(2.,1/np.sqrt(np.maximum(norm,1e-30)))
            else:
                change = grad-prev
                dot = -(move*change).sum(1)
                top, bottom = (dot,ch.power(change)) if i%2 else (ch.power(move),dot)
                step = np.clip(np.divide(top,bottom,out=step,where=bottom>1e-20),1e-6,50.)
            prev = grad.copy()
            move = np.zeros_like(grad)
            active = np.flatnonzero(norm>1e-16)
            if not len(active):
                break
            for _ in range(15):
                angle = step[active,None]*prev[active]
                trial = phase[active]*np.exp(1j*angle)
                new, score, direction = objective(a[active],cov[active],trial,gamma)
                ok = new>=value[active]+1e-4*step[active]*norm[active]
                take = active[ok]
                phase[take], grad[take] = trial[ok], direction[ok]
                value[take], move[take] = new[ok], angle[ok]
                best[take] = np.maximum(best[take],score[ok])
                active = active[~ok]
                if not len(active):
                    break
                step[active] *= .5
    return best


def spectral(a, cov):
    """Eq. (S3.71). Minimum over 70 spectral trials on SM p. 65."""
    n, m, branches, k = a.shape
    white = np.linalg.solve(np.linalg.cholesky(cov),a)
    p, lam = np.full((n,k),1/k), np.full((n,m),1/m)
    best = np.ones(n)
    for i in range(70):
        b = (white*np.sqrt(lam)[:,:,None,None]).reshape(n,m*branches,k)
        mu, u = np.linalg.eigh((b/p[:,None,:])@ch.adj(b))
        best = np.minimum(best,mu[:,-1])
        scaled = mu/mu[:,[-1]]
        w = np.exp((10+2*i)*(scaled-1))
        w /= w.sum(1,keepdims=True)
        mag = np.sqrt((abs(ch.adj(b)@u)**2@w[...,None])[...,0])
        load = (abs(u)**2@(w*scaled)[...,None]).reshape(n,m,branches).sum(2)
        p = .75*p+.25*mag/mag.sum(1,keepdims=True)
        lam *= np.exp(-.07*(load/lam-1)/np.sqrt(1+i/10))
        lam /= lam.sum(1,keepdims=True)
    return best


def compare(rng, count, put):
    """Eqs. (13), (S4.1), (S4.4)–(S4.8). Paired design and acquisition scores."""
    from .simulate import stats
    k = 64
    samples = []
    for start in range(0,count,256):
        n = min(count-start,256)
        g = ch.cn(rng,n,k)
        h = ch.cn(rng,n,4,2,k)
        norm = ch.power(g)
        s = h[:,:,0].sum(1)
        err = np.sqrt(KAPPA/k*(ch.power(s)+4*DL))[:,None]*ch.cn(rng,n,k)
        g0 = g/np.sqrt(norm[:,None])
        phase = -np.angle(s*g)
        noisy = -np.angle(s*g+err)
        cov = h@ch.adj(h)+DL*np.eye(2)
        a = h*abs(g0)[:,None,None,:]

        def score(angle):
            return ch.user_ratios(h,g0*np.exp(1j*angle)).min(1)

        def quantize(angle, bits):
            step = 2*np.pi/2**bits
            return np.rint(angle/step)*step

        values = [score(0), score(-np.angle(g*h[:,0,0])), score(phase),
                  ascent(a,cov,np.exp(-1j*np.angle(s))), spectral(a,cov)]
        values.extend(score(quantize(phase,i)) for i in (1,2,3))
        values.extend([score(noisy),score(quantize(noisy,2))])
        samples.append(fc(ch.threshold(np.column_stack(values),norm[:,None]),k,FAR))
    labels = ('P0','P1','P2','iterative','spectral','1-bit','2-bit','3-bit','noisy','noisy+2-bit')
    for j, data in enumerate(np.concatenate(samples).T):
        put('a',labels[j],j,*stats(data))
