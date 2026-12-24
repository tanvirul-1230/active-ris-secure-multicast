"""Short independent-block simulations for the figure and table commands."""
from collections import defaultdict

import numpy as np

from . import channels as ch
from . import laws, saddle
from .aligned import crossing, net, crossover
from .parameters import BASE, BLOCKS, DL, FAR, KAPPA, MODES, P0, SEED
from .series import FIGURES, TABLES, Series, markers


def stats(values):
    """Sample mean and one standard error of independent scores, SM Sec. S4-I."""
    return values.mean(), values.std(ddof=1)/np.sqrt(len(values))


def ratio_stats(a, b, exponent=1):
    """Eq. (55) and Fig. 4, SM Sec. S4-I. Retain covariance in the ratio error."""
    x, y = a.mean(), b.mean()
    if y <= 0:
        return np.nan, np.nan
    return x/y**exponent, stats((a-exponent*x/y*b)/y**exponent)[1]


def pair_stats(scores):
    """Eqs. (14), (55), (S4.1). Average over all six unordered pairs."""
    single = scores.mean(1)
    pair = np.sort(scores,axis=1)[:,:3]@np.array([3.,2.,1.])/6
    return ratio_stats(pair,single,2)


def dependence(rng, n, put):
    """Eqs. (14), (55)–(58), (S4.1). Calibrate the constant threshold independently."""
    for k in (64,80,96,112,128,144,160,185):
        pilot, gain = ch.nominal(rng,n,k)
        target = laws.fc(ch.threshold(pilot,gain[:,None]),k,DL).mean()
        cut = np.quantile(pilot,target)
        beta, norm = ch.nominal(rng,n,k)
        for rate in ([0,.25,.5,.75,1.,1.25,1.5,2.] if k in (64,128) else [1.]):
            scores = laws.fc(ch.threshold(beta,norm[:,None],rate),k,DL)
            if k in (64,128):
                put('c',f'K{k}',rate,*pair_stats(scores))
            if rate != 1:
                continue
            put('b','Common',k,*pair_stats(scores))
            put('d','Multicast',k,*stats(scores.max(1)))
            p, se = stats(scores.mean(1))
            put('d','Independent',k,1-(1-p)**4,4*(1-p)**3*se)
        # Tilt both tested rows, also at the smaller sizes to resolve rare pairs.
        shift = np.interp(k,[64,96,128,144,160,185],[.35,.6,.85,1,1.15,1.35])
        pairs = ch.shifted_pair(rng,n,k,cut,shift)
        p, se = stats((beta<cut).mean(1))
        joint, error = stats(pairs)
        if p>0:
            put('b','Constant',k,joint/p**2,np.hypot(error/p**2,2*joint*se/p**3))
        else:
            put('b','Constant',k,np.nan,np.nan)


def fixed_markers(name, rng, n, put):
    """Eqs. (7)–(16), (S4.1). Conditional site scores and distance quantiles."""
    k = BASE.K
    rx = 'SCS' if name=='s11' else 'MRC'
    if name in ('s11','s12'):
        # Couple group sizes by prefix minima and average the site law conditionally.
        samples = []
        for size in ch.chunks(n,k,32):
            g = ch.cn(rng,size,k)
            u = g/np.sqrt(ch.power(g))[:,None]
            h = ch.cn(rng,size,16,2,k)
            beta = ch.user_ratios(h,u,selection=rx=='SCS')
            samples.append(np.minimum.accumulate(beta,axis=1))
        beta = np.concatenate(samples)
        for mode in MODES:
            for m in markers(name)['a',mode].x:
                scores = 1-laws.survival(beta[:,int(m)-1],k,DL,mode)
                put('a',mode,m,*stats(scores))
        if name=='s12':
            return

    ratios = []
    gain, site_power, site_energy = [], [], []
    for size in ch.chunks(n,k,20):
        g = ch.cn(rng,size,k)
        h = ch.cn(rng,size,8,2,k)
        u, norm = ch.direction(g,h,'P0')
        gain.append(norm)
        ratios.append(ch.user_ratios(h,u))
        e = ch.cn(rng,size,4,k)
        site_power.append(abs(np.einsum('blk,bk->bl',e,u))**2)
        site_energy.append(ch.power(e))
    norm = np.concatenate(gain)
    weakest = np.minimum.accumulate(np.concatenate(ratios),axis=1)
    projected, energy = np.concatenate(site_power), np.concatenate(site_energy)
    for (panel,label), series in markers(name).items():
        if (name,panel) in (('s11','a'),('fig6','b')):
            continue
        for x in series.x:
            if name=='s13':
                group, level = label.split()
                b = weakest[:,int(group[1:])-1]
                r = np.maximum(0., (b-BASE.loads(power=x)[0]/norm)/2)
                # Eq. (8) inverted in d_E, then the order statistic of Supplement S4-II-D.
                d = np.max(projected/np.maximum(r[:,None],1e-30)-energy,axis=1)
                distances = BASE.user_m*(np.maximum(d,0)/DL)**(1/BASE.exponent)
                q = 1-float(level)
                value = np.quantile(distances,q)
                splits = np.array_split(distances,min(16,max(2,n//20)))
                error = stats(np.array([np.quantile(a,q) for a in splits]))[1]
                put(panel,label,x,value,error)
            else:
                if panel=='c':
                    m, kind, site, power = int(label[1:]), 'MRC', x, 10
                else:
                    kind, group = label.split()
                    m, site, power = int(group[1:]), 20 if name=='fig6' else 10, x
                v, dl, de = BASE.loads(power=power,site=site)
                # When success is rare, average over the users conditional on
                # the four sampled antenna rows using Eqs. (20) and (21).
                if name=='s11' and panel=='b':
                    eve = (projected/(energy+de)).max(1)
                    score = 1-laws.user_survival(2*eve+v/norm,k,dl,m,kind)
                else:
                    r = np.maximum(0., (weakest[:,m-1]-v/norm)/2)
                    score = laws.survival(r,k,de,'NC-SC')
                put(panel,label,x,*stats(score))


def grouping(name, rng, n, put):
    """Eqs. (11), (32)–(35), (38). Same rows for all partitions and modes."""
    samples = defaultdict(list)
    for size in ch.chunks(n,16):
        g = ch.cn(rng,size,16)
        u = g/np.sqrt(ch.power(g))[:,None]
        e = ch.cn(rng,size,8,16)
        if name=='fig3':
            for i in range(1,5):
                results = ch.receivers(e,u,1.,(3+i,5-i))
                for mode in ['C-MRC','C-SC']:
                    samples['c',mode,i].append(results[mode])
        elif name=='ts22':
            for rho in [0.,.5,.9]:
                h = e.copy()
                h[:,1::2] = rho*e[:,::2]+np.sqrt(1-rho**2)*e[:,1::2]
                a = ch.receivers(h,u,1.,(4,4))['C-MRC']
                b = ch.receivers(h[:,[0,2,4,6,1,3,5,7]],u,1.,(4,4))['C-MRC']
                for label,score in zip(['Contiguous','Separated','Difference'],[a,b,b-a]):
                    samples['a',label,rho].append(score)
        else:
            for (p,label), series in markers(name).items():
                groups = tuple(map(int,label.split('+')))
                for d in series.x:
                    y = ch.receivers(e,u,d,groups)
                    base = ch.receivers(e,u,d,(8,))
                    samples[p,label,d].append(np.array([y['FC']-y['C-MRC'],
                                                       y['FC']-base['C-MRC']]))
    for key, parts in samples.items():
        if name=='s22':
            put(*key,*ratio_stats(*np.concatenate(parts,axis=1)))
        else:
            put(*key,*stats(np.concatenate(parts)))


def cooperation(rng, n, put):
    """Eqs. (37), (40), (60), (S4.1). Paired outage gaps and tilted FC ratio."""
    grouping('fig3',rng,n,put)
    beta, norm = ch.nominal(rng,n,256,profile='P0')
    r = ch.threshold(beta.min(1),norm)
    cap = saddle.stationary(2,1.,1.)[0]
    for (p,mode),series in markers('fig3').items():
        for x in series.x:
            if p in 'ab':
                d = BASE.loads(site=x)[2]
                scores = (laws.gap(r,256,d) if p=='a' else
                          laws.fc(r,256,d)-laws.survival(r,256,d,mode))
                put(p,mode,x,*stats(scores))
            if p=='d':
                k = int(x)
                b, g, w = ch.tilted(rng,n,k,2,k,cap,branches=1)
                threshold = ch.threshold(b.min(1),g)
                full = laws.fc(threshold,k,k)
                put(p,mode,x,*ratio_stats(w*full,w*(full-laws.gap(threshold,k,k))))


def profile_draws(name, rng, n, put):
    """Eqs. (13)–(18), (64). Paired rate draws or conditional profile outage."""
    if name=='s31':
        for (p,profile), series in markers(name).items():
            k = 64 if p=='a' else 256
            for x in series.x:
                m = int(x)
                if profile=='P2':
                    cap = saddle.leading(k,m,DL/k,FAR/k)[1]
                    beta, norm, w = ch.tilted(rng,n,k,m,DL,cap)
                else:
                    beta, norm = ch.nominal(rng,n,k,m,profile)
                    w = 1.
                put(p,profile,x,*stats(w*laws.fc(ch.threshold(beta.min(1),norm),k,FAR)))
        return
    sizes = {'fig5':[64], 's42':[64,256]}.get(name,[32,64,128,256,512])
    for k in sizes:
        samples = defaultdict(list)
        for size in ch.chunks(n,k,12):
            g = ch.cn(rng,size,k)
            h = ch.cn(rng,size,4,2,k)
            e = ch.cn(rng,size,4,k)
            for profile in ('P0','P1','P2'):
                u, norm = ch.direction(g,h,profile)
                b = ch.user_ratios(h,u).min(1)
                eve = ch.receivers(e,u,FAR,())['FC']
                samples[profile].append(ch.rate_score(b,norm,eve))
        samples = {key:np.concatenate(v) for key,v in samples.items()}
        if name=='ts31':
            put('a','Simulation',k,*stats(samples['P2']))
        elif name=='ts45':
            x, y = samples['P0'], samples['P2']
            a, b = x.mean(), y.mean()
            put('a','Simulation',k,crossover(k,a,b),stats(k*(b*x-a*y)/(b-a)**2)[1])
        else:
            p = 'b' if name=='fig5' or k==256 else 'a'
            for (panel,profile),series in markers(name).items():
                if panel==p:
                    for t in series.x:
                        put(p,profile,t,*stats(net(k,profile,t,samples[profile])))


def rare_outages(name, rng, n, put):
    """Eqs. (S3.16), (S3.56), (S4.1). Tagged-saddle conditional FC scores."""
    for (panel,label), series in markers(name).items():
        if name=='fig5' and panel=='b':
            continue
        for x in series.x:
            k = int(x)
            dl = DL*k/64 if name=='ts44' else DL
            de = FAR*k/64 if name=='ts44' else FAR if label=='20m' else DL
            cap = saddle.leading(k,4,dl/k,de/k)[1]
            if name=='ts44':
                mu = P0/4/(1+dl/k)
                cap = min(.999*mu, saddle.stationary(4,dl/k,de/k)[0]+mu*min(.29,4.5/k))
            beta, norm, w = ch.tilted(rng,n,k,4,dl,cap)
            scores = laws.fc(ch.threshold(beta,norm[:,None]),k,de)
            y = scores.sum(1) if label=='Union' else scores.max(1)
            put(panel,label,x,*stats(y*w))


def correlation(name, rng, n, put):
    """Eqs. (11), (13), (15), (S4.13). Explicit correlated user and site rows."""
    cases = defaultdict(set)
    for (panel,label),series in markers(name).items():
        if panel=='b':
            rates, half = ch.critical_draws(rng,n,int(label[1:]))
            for x, y in zip(rates,half):
                put(panel,label,x,y,np.nan)
        else:
            k = int(label[1:]) if name=='fig7' else int(panel)
            cases[k].update(series.x)
    for k, levels in cases.items():
        samples = defaultdict(list)
        for size in ch.chunks(n,k,12):
            g = ch.cn(rng,size,k)
            h = ch.cn(rng,size,4,2,k)
            e = ch.cn(rng,size,4,k)
            u, norm = ch.direction(g,h,'P2')
            cut = ch.threshold(ch.user_ratios(h,u).min(1),norm)
            if k==256:
                # Supplement S4-I. Use a mixture of nominal draws and four
                # shifts of the first-branch residuals. Their sum is unchanged.
                shifted, weights = ch.weak_row_shift(rng,h,u)
                rare_cut = ch.threshold(ch.user_ratios(shifted,u).min(1),norm)
            for rho in sorted(levels):
                rare = k==256 and rho<=.4
                channel, threshold, w = (shifted,rare_cut,weights) if rare else (h,cut,1.)
                for tag in (['Four','One'] if name=='ts43' else ['Four']):
                    source = channel[:,:,0] if tag=='Four' else channel[:,:1,0]
                    rows = rho*source+np.sqrt(1-rho**2)*e
                    vals = ch.receivers(rows,u,FAR,() if name=='fig7' else (2,2))
                    for mode in (['FC'] if name=='fig7' else ['FC','C-SC']):
                        key = ('a',f'K{k}') if name=='fig7' else (str(k),tag+' '+mode)
                        if key in markers(name) and rho in markers(name)[key].x:
                            samples[*key,rho].append(w*(vals[mode]>threshold))
        for key, data in samples.items():
            put(*key,*stats(np.concatenate(data)))


def tolerance(name, rng, n, put):
    """Eqs. (37), (40), (S4.1). Average paired conditional scores over user channels."""
    from .fixed import dimensions
    for (p,label),series in markers(name).items():
        k, sites, antennas = dimensions(label)
        b, g = ch.nominal(rng,n,k,profile='P0',d=1.)
        r = ch.threshold(b.min(1),g)
        for x in series.x:
            score = (laws.gap(r,k,k*x,sites,sites*antennas) if name=='s21'
                     else laws.fc(r,k,k*x))
            put(p,label,x,*stats(score))


def receiver_comparison(rng, n, put):
    """Eqs. (11), (35), (37), (S4.1). Conditional outages and explicit fusion at K=3."""
    for profile in ('P0','P2'):
        beta, norm = ch.nominal(rng,n,64,profile=profile)
        r = ch.threshold(beta.min(1),norm)
        for site in [5,10,15,20,25]:
            d = BASE.loads(site=site)[2]
            y, loss = laws.fc(r,64,d), laws.gap(r,64,d)
            put('a',profile+' FC',site,*stats(y))
            put('a',profile+' C-MRC',site,*stats(y-loss))
            put('b',profile+' gap',site,*stats(loss))
    g = ch.cn(rng,n,3)
    e = ch.cn(rng,n,4,3)
    for d in [.001,1,100,1000]:
        res = ch.receivers(e,g/np.sqrt(ch.power(g))[:,None],d,local=True)
        for key in ('FC','C-MRC','Local whitening'):
            put('c',key,d,*stats(res[key]))


def size_and_pilots(rng, n, put):
    """Eqs. (62), (S1.9), (S3.67), Supplement S4-II-D. Bracket each target on the tested grid."""
    grid = np.array([32,48,64,96,128,160,192,256,320,384,512,768,1024,1536,2048])
    for m in range(2,17):
        estimates = {}

        def estimate(j):
            k = int(grid[j])
            if k not in estimates:
                cap = saddle.leading(k,m,DL/k,DL/k)[1]
                b,g,w = ch.tilted(rng,n,k,m,DL,cap,tag_only=True)
                estimates[k] = stats(m*w*laws.fc(ch.threshold(b[:,0],g),k,DL))
            return estimates[k]

        for target in (.1,.01,.001):
            i = np.searchsorted(grid,crossing(m,target))
            while i<len(grid)-1 and estimate(i)[0]>target:
                i += 1
            while i>1 and estimate(i-1)[0]<=target:
                i -= 1
            for stage, j in [('prev',i-1),('at',i)]:
                put('a',f'{target} {stage}',m,grid[j],np.nan)
                put('scores',f'{target} {stage}',m,*estimate(j))

    results = defaultdict(list)
    for size in ch.chunks(n,64):
        g = ch.cn(rng,size,64)
        h = ch.cn(rng,size,4,2,64)
        u, norm = ch.direction(g,h,'P2')
        x = np.einsum('bmak,bk->bma',h,u)
        shared = np.einsum('bmak,bk->bma',h,ch.cn(rng,size,64))
        noise = shared+np.sqrt(DL)*ch.cn(rng,size,4,2)
        for t in (2,8,32):
            w = x+np.sqrt(KAPPA/norm/t)[:,None,None]*noise
            b = ch.user_ratios(h,u,weights=w).min(1)
            results[t].append(laws.fc(ch.threshold(b,norm),64,FAR))
    for t, data in results.items():
        put('b','LS',t,*stats(np.concatenate(data)))


def scan(rng, n, put):
    """Eqs. (7), (13), (62), (S4.1). Prefix scan used for Table S4.2."""
    sums = np.zeros((2,320))
    squares = np.zeros_like(sums)
    for size in ch.chunks(n,320):
        g = ch.cn(rng,size,320)
        h = ch.cn(rng,size,4,2,320)
        direction = abs(g)*np.exp(-1j*np.angle(h[:,:,0].sum(1)))
        norm = np.cumsum(abs(g)**2,axis=1)
        x = np.cumsum(h*direction[:,None,None,:],axis=-1)/np.sqrt(norm[:,None,None,:])
        z = (abs(x)**2).sum(2)
        diag = ((np.cumsum(abs(h)**2,axis=-1)+DL)*abs(x)**2).sum(2)
        cross = x[:,:,0].conj()*x[:,:,1]*np.cumsum(h[:,:,0]*h[:,:,1].conj(),axis=-1)
        beta = z*z/(diag+2*cross.real)
        r = ch.threshold(beta,norm[:,None,:])
        values = laws.fc(r,np.arange(1,321),DL)
        for j, a in enumerate((values.max(1), values.sum(1))):
            sums[j] += a.sum(0)
            squares[j] += (a*a).sum(0)
    for j,label in enumerate(('Multicast','Union')):
        for k,mean in enumerate(sums[j]/n,1):
            put('a',label,k,mean,np.sqrt(max(0.,squares[j,k-1]/n-mean**2)/(n-1)))


def simulate(name, blocks=BLOCKS, seed=SEED):
    """Draw fresh markers. Each command has a reproducible independent stream."""
    rng = np.random.default_rng([seed, (FIGURES+TABLES).index(name)])
    groups = defaultdict(list)

    def put(panel,label,x,y,se):
        groups[panel,label].append((x,y,se))

    if name=='fig3':
        cooperation(rng,blocks,put)
    elif name=='fig4':
        dependence(rng,blocks,put)
    elif name in ('fig6','s11','s12','s13'):
        fixed_markers(name,rng,blocks,put)
        if name=='fig6':
            from .design import sweep
            sweep(rng,blocks,put)
    elif name in ('fig7','ts43'):
        correlation(name,rng,blocks,put)
    elif name in ('s21','s45'):
        tolerance(name,rng,blocks,put)
    elif name in ('s22','ts22'):
        grouping(name,rng,blocks,put)
    elif name=='s44':
        receiver_comparison(rng,blocks,put)
    elif name=='s46':
        size_and_pilots(rng,blocks,put)
    elif name=='ts41':
        from .design import compare
        compare(rng,blocks,put)
    elif name=='ts42':
        scan(rng,blocks,put)
    if name in ('fig5','s31','s42','ts31','ts45'):
        profile_draws(name,rng,blocks,put)
    if name in ('fig5','s43','ts44'):
        rare_outages(name,rng,blocks,put)
    return {key:Series(*np.array(sorted(values)).T) for key,values in groups.items()}
