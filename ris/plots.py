"""Vector figures for the main paper and supplement."""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import NullFormatter
from scipy.interpolate import CubicSpline, PchipInterpolator

from .aligned import rates, crossover
from .parameters import BASE, MODES, SIZES
from .series import markers, Series

INK, BLUE, RED, GREEN, PURPLE = '#162735','#006fa6','#c84d15','#00805d','#86456c'
COLORS = (INK,BLUE,RED,GREEN,PURPLE)
SYMBOLS = 'os^Dv'
DIST = 'Site distance (m)'
SIZE = 'Surface elements, $K$'
USERS = 'Number of users, $M$'
RATE = 'Target rate (bit/s/Hz)'
LENGTH = 'Block length (symbols)'
POWER = 'Total power (dBm)'
OUTAGE = 'Secrecy outage'
PNZ = 'Non-zero secrecy probability'
NET = 'Rate (bit/s/Hz)'
PAIR = r'$p_{oo}/p_o^2$'
LABELS = {
    'fig3':[(DIST,'FC minus C-MRC','y'), (DIST,'FC minus other','y'),
            ('Group sizes','Mean ratio',''), (SIZE,'FC / C-MRC outage','x')],
    'fig4':[(r'Load ratio, $\zeta$',r'$(2D_1-D_2)/D_1$',''), (SIZE,PAIR,'y'),
            (RATE,PAIR,'y'), (SIZE,'Multicast outage','y')],
    'fig5':[(SIZE,'Outage','y'),(LENGTH,NET,'x')],
    'fig6':[(POWER,OUTAGE,''),(SIZE,OUTAGE,'y')],
    'fig7':[(r'Amplitude correlation, $\rho$',OUTAGE,'y'),(RATE,'Critical correlation','')],
    's11':[(USERS,PNZ,'xy'),(POWER,OUTAGE,''),(DIST,OUTAGE,'y')],
    's12':[(USERS,PNZ,'xy')],
    's13':[(POWER,DIST,'')],
    's21':[(r'Eavesdropper load, $d_E/K$','Outage gap','xy')]*3,
    's22':[(r'Eavesdropper noise, $d_E$','Relative gap','x'),('Tolerance','Settings accepted','')],
    's31':[(USERS,OUTAGE,'xy')]*2,
    's41':[('$x$ (m)','$y$ (m)','')]*2,
    's42':[(LENGTH,NET,'x')]*2,
    's43':[(SIZE,'Multicast outage','xy'),(SIZE,'Prediction / simulation','x')],
    's44':[(DIST,'Outage probability','y'),(DIST,'FC excess outage','y'),
            ('Normalized site noise','Mean ratio','x')],
    's45':[(r'Normalized noise, $d_E/K$',r'Array loading, $L/K$','')]*2,
    's46':[(USERS,'Elements for union target',''),('Effective-channel pilots','P2 outage','x')]
}


def geometry(axes):
    """Table II and Fig. S4.1, top view with equal scales in metres."""
    x, y = BASE.surface
    for ax in axes:
        ax.set_aspect('equal')
        ax.add_patch(plt.Circle(BASE.region, BASE.radius, ec=GREEN, fill=False, lw=1.4))
        ax.plot(*zip(BASE.source,BASE.surface), '--', color=INK, lw=1)
        ax.plot(*BASE.source, '^', color=INK, ms=7)
        ax.plot(x,y,'s',color=BLUE,ms=7)
    a,b = axes
    a.set(xlim=(-25,375),ylim=(-125,125))
    a.text(0,-89,'Source (0, −60)')
    a.text(164,83,'Surface (300, 10)',color=BLUE)
    a.text(72,-5,f'{math.dist(BASE.source,BASE.surface):.1f} m')
    a.text(138,-81,'User region, 50 m radius',color=GREEN)
    b.set(xlim=(261,339),ylim=(-24,50))
    phi = np.deg2rad([95,120,135,170])
    b.plot(x+10*np.cos(phi), y+10*np.sin(phi),'o',mfc='white',mec=GREEN)
    distance = np.array([5,10,20])
    phi = np.deg2rad(-35)
    b.plot(x+distance*np.cos(phi), y+distance*np.sin(phi), 'x:',color=RED)
    b.text(268,29,'Users, 10 m',color=GREEN)
    b.text(301,17,'Surface',color=BLUE)
    b.text(278,-13,'Sites at 5, 10 and 20 m',color=RED)


def heatmap(ax,p,lines):
    """Fig. S4.5, Eq. (40) divided by the FC estimate only in panel (b)."""
    from matplotlib.patches import Patch
    y = np.stack([lines[p,f'K{k}'].y for k in SIZES])
    colors = ['#edf1f4','#b8dbe7','#6494ad','#113858']
    levels = ['< 0.0001','0.0001–0.001','0.001–0.003','≥ 0.003']
    ax.grid(False)
    ax.pcolormesh(np.arange(38)-.5,np.arange(10)-.5,y,cmap=ListedColormap(colors),
                  norm=BoundaryNorm([0,.0001,.001,.003,2],4))
    ax.set_yticks(range(9),[f'{4/k:.2g}' for k in SIZES])
    ax.set_xticks(np.linspace(0,36,6),['0.002','0.02','0.2','2','20','200'])
    ax.set_ylim(8.5,-.5)
    for threshold in (.001,.01,.05):
        if np.nanmax(y)>threshold:
            ax.contour(y,levels=[threshold],colors=[INK if threshold==.001 else 'white'],
                       linestyles=['-' if threshold==.001 else '--'],linewidths=1.25)
    ax.legend([Patch(color=c) for c in colors],levels,ncol=2,loc='upper center',
              bbox_to_anchor=(.5,-.23))


def panel(ax, name, p, lines, points):
    """Panel-specific legends, ranges and marker locations."""
    def draw(key, color, symbol=None, style='-', label=None, marker_key=None,
             bars=False, shift=1., size=4., mask=None):
        curve = lines.get((p,key))
        data = points.get((p,marker_key or key))
        title = key if label is None else label
        if curve is not None:
            x,y = curve.x, curve.y
            if (name,p) in [('fig4','c'),('fig7','a')]:
                interp = CubicSpline if name=='fig4' else PchipInterpolator
                smooth = interp(x,np.log(y))
                x = np.linspace(x[0],x[-1],200)
                y = np.exp(smooth(x))
            ax.plot(x,y,color=color,ls=style,lw=1.65)
        if data is not None and symbol:
            use = np.ones(len(data.x),dtype=bool) if mask is None else mask
            if ax.get_yscale()=='log':
                use = use & (data.y>0)
            err = data.se[use] if bars and data.se is not None else None
            ax.errorbar(data.x[use]*shift,data.y[use],yerr=err,marker=symbol,
                        color=color,ms=size,mfc='white' if symbol!='x' else color,
                        ls=style if name=='s44' else 'none',
                        capsize=1.6,elinewidth=.85,lw=1.3,zorder=4)
        if title:
            ax.plot([],[],ls=style if curve is not None or name=='s44' else 'none',
                    marker=symbol,color=color,ms=size,mfc='white',label=title)

    def ticks(values):
        ax.set_xticks(values,[str(v) for v in values])
        ax.xaxis.set_minor_formatter(NullFormatter())

    def rule(y):
        ax.axhline(y,color='#596775',lw=.9,zorder=1)

    if name=='fig3':
        if p=='a':
            draw('C-MRC',BLUE,'o',bars=True)
            ax.set_ylim(2e-7,3e-5)
        elif p=='b':
            for key,c,s in [('NC-SC',BLUE,'s'),('NC-MRC',INK,'o'),('C-SC',RED,'^')]:
                draw(key,c,s)
            ax.set_ylim(1e-4,2.2)
        elif p=='c':
            draw('C-MRC',BLUE,'o',bars=True)
            draw('C-SC',RED,'^','--',bars=True)
            ax.set_xticks(range(1,5),['4+4','5+3','6+2','7+1'])
            ax.set_ylim(.165,.395)
        else:
            draw('Ratio',BLUE,'o',label='Finite size',bars=True)
            draw('Limit',INK,style='--',label='Limit $1/C$')
            ax.set(xlim=(12.5,2700),ylim=(1.003,1.056))
            ticks([16,64,256,1024])
    elif name=='fig4':
        if p=='a':
            for m,c,ls in [(2,INK,'-'),(4,RED,'--'),(8,BLUE,'-.')]:
                draw(f'M{m}',c,style=ls,label=f'$M={m}$')
            ax.set(ylim=(-.62,1.05),xlim=(0,8.2))
            rule(0)
        if p=='b':
            draw('Common',RED,'^',label=r'Common $\Xi$',bars=True)
            draw('Constant',BLUE,'o','--',bars=True)
            rule(1)
        if p=='c':
            draw('K64',INK,'o',label='$K=64$')
            draw('K128',RED,'^',label='$K=128$')
            rule(1)
        if p=='d':
            draw('Multicast',BLUE,'o',label='$P_o$',bars=True)
            draw('Independent',RED,'^','--',label='$Q_o$',bars=True)
        if p in 'bd':
            ticks([64,96,128,160,192])
    elif name=='fig5' and p=='a':
        draw('Multicast',BLUE,'o',label='$P_o$')
        draw('Union',RED,'^','--',label='$Mp_o$')
        draw('Bound',INK,style='-.',label='$MU_K$')
        rule(.01)
        ax.set_ylim(1.5e-5,5)
    elif name in ('fig5','s42'):
        k = 256 if name=='s42' and p=='b' else 64
        draw('P0',INK,'o')
        if name=='s42':
            draw('P1',BLUE,'s','--',label='P1 bound')
        draw('P2',RED,'^')
        gross = rates(k)
        t = crossover(k,gross['P0'],gross['P2'])
        ax.axvline(t,color='#53646c',lw=1,ls=':',label=rf'$T_c^*={t:.1f}$')
        ticks([50,200,500,2000])
    elif (name,p) in [('fig6','a'),('s11','b')]:
        for j,m in enumerate([1,2,4,8]):
            draw(f'MRC M{m}',COLORS[j],SYMBOLS[j] if name=='fig6' else 'o',label=f'$M={m}$')
            if name=='s11':
                draw(f'SCS M{m}',COLORS[j],'s','--',label='')
        if name=='s11':
            ax.set_ylim(.77,1.015)
            ax.plot([],[],'o-',color=INK,mfc='white',ms=4,label='MRC')
            ax.plot([],[],'s--',color=INK,mfc='white',ms=4,label='SCS')
    elif name=='fig6':
        for key,c,symbol,ls in [('P2',BLUE,'o','-'),('P2 noisy',BLUE,'s','--'),('max-min',RED,'^','-'),
                                ('max-min noisy',RED,'D','--'),('bound',INK,None,':')]:
            if symbol:
                draw(key,c,symbol,ls)
            if (p,key) not in lines and (p,key) in points:  # simulated values joined
                s = points[p,key]
                ax.plot(s.x,s.y,ls=ls,color=c,lw=1.3,label='Bound (S3.71)' if key=='bound' else None)
        ax.axhline(.01,color='#53646c',lw=.8)
    elif name=='s13':
        for m,c,ls in [(1,INK,'-'),(4,RED,'--')]:
            for level,symbol in zip(['0.1','0.5','0.9'],'os^'):
                draw(f'M{m} {level}',c,symbol,ls,label=f'$M={m}$, {level}',bars=True)
        ax.set(xlim=(-10,40),ylim=(4,52))
    elif name=='fig7':
        if p=='a':
            draw('K64',BLUE,'o',label='$K=64$')
            draw('K256',RED,'^',label='$K=256$')
            ax.set_ylim(1e-5,2)
        else:
            for j,l in enumerate([2,4,8]):
                draw(f'L{l}',COLORS[j],SYMBOLS[j],label=f'$L={l}$')
    elif name=='s12' or (name=='s11' and p=='a'):
        for i,mode in enumerate(MODES):
            draw(mode,COLORS[i],SYMBOLS[i],['-','--','-.',':','--'][i])
        ticks([1,2,4,8,16])
    elif name=='s11':
        for i,m in enumerate([1,2,4]):
            draw(f'M{m}',COLORS[i],SYMBOLS[i],label=f'$M={m}$')
    elif name=='s21':
        key = {'a':'K','b':'B','c':'N'}[p]
        levels = {'a':[2,4,8,32],'b':[2,4,6],'c':[1,2,4,6]}[p]
        for i,j in enumerate(levels):
            code = f'{key}{j}'
            use = markers('s21')[p,code].y*2**20 >= 10
            draw(code+' exact',COLORS[i],SYMBOLS[i],label=f'{key} = {j}',
                 marker_key=code,bars=True,size=3.1,mask=use)
            draw(code+' cert',COLORS[i],style='--',label='')
        for tol in [.001,.01]:
            ax.axhline(tol,color='#768389',ls=':',lw=1)
        ax.set_ylim(1e-7,.1)
        ax.plot([],[],color=INK,ls='--',label='Upper sum')
    elif name=='s22':
        if p=='a':
            draw('Two',BLUE,'s',marker_key='4+4',label='4+4',bars=True)
            draw('5+3',BLUE,'D',bars=True)
            draw('6+2',BLUE,'^',bars=True)
            draw('Four',RED,'v',marker_key='2+2+2+2',label='Four pairs',bars=True)
            draw('Two limit',BLUE,style=':',label='Two-group limit')
            draw('Four limit',RED,style=':',label='Four-pair limit')
            ax.set_ylim(.50,1.02)
        else:
            s = lines[p,'Accepted']
            bars = ax.bar([0,1,2],s.y,color='#c7e4ef',edgecolor=BLUE,width=.62)
            ax.set_xticks(range(3),[str(v) for v in s.x])
            ax.bar_label(bars,padding=4)
            ax.set_ylim(0,890)
    elif name=='s31':
        draw('P0',INK,'o',shift=2**(-.085))
        draw('P1',BLUE,'s','--',label='P1 bound',shift=2**.085)
        draw('P2',RED,'^')
        ticks([1,2,4,8])
        ax.set_ylim((6e-7,4) if p=='a' else (1e-27,50))
    elif name=='s43':
        for dist,c,symbol in [('20m',BLUE,'o'),('10m',RED,'s')]:
            for label,ls in [('Leading','--'),('Corrected','-')]:
                key = dist+' '+label
                series = lines[p,key]
                if p=='b':
                    raw = points['a',dist]
                    where = np.searchsorted(raw.x,series.x)
                    err = series.y*raw.se[where]/raw.y[where]
                    points[p,key] = Series(series.x,series.y,err)
                marker = ('^' if c==BLUE else 'v') if label=='Leading' else symbol
                draw(key,c,marker if p=='b' or label=='Corrected' else None,
                     ls,marker_key=key if p=='b' else dist,
                     label=dist+' '+label.lower(),bars=p=='b')
            if p=='a':
                draw(dist+' Bound',c,style=':',label=dist+' bound')
        if p=='b':
            ticks([32,64,128,256,512,1024])
            rule(1)
        else:
            ticks([32,64,128,256])
            ax.set(xlim=(28,300),ylim=(1e-6,3))
    elif name=='s44':
        if p=='a':
            for label,c,symbol in [('P0',BLUE,'o'),('P2',RED,'s')]:
                draw(label+' FC',c,symbol,bars=True)
                draw(label+' C-MRC',c,'x','--',bars=True)
        if p=='b':
            draw('P0 gap',BLUE,'o',':',bars=True)
            draw('P2 gap',RED,'s',':',bars=True)
        if p=='c':
            draw('FC',INK,'^',bars=True)
            draw('Local whitening',BLUE,'o','--',bars=True)
            draw('C-MRC',RED,'s',':',bars=True)
    elif name=='s45':
        heatmap(ax,p,lines)
    elif name=='s46':
        if p=='a':
            for j,key in enumerate(['0.1','0.01','0.001']):
                c = COLORS[j]
                draw(key,c,style=['-','--',':'][j],label='Target '+key)
                low, high = points[p,key+' prev'], points[p,key+' at']
                x = high.x+.16*(j-1)
                ax.vlines(x,low.y,high.y,color=c,lw=.85)
                ax.plot(x,high.y,['s','o','^'][j],mfc='white',ms=4,color=c)
            ticks(list(range(2,17,2)))
        else:
            draw('LS',BLUE,'o',label='Estimated MRC',bars=True,size=5.)
            ticks([2,8,32])


def render(name, lines, points, path):
    """Render a single numbered figure, including all its panels."""
    points = dict(points)
    labels = LABELS[name]
    cols = 2 if len(labels)==4 else len(labels)
    rows = len(labels)//cols
    style = {'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
             'axes.labelcolor':INK,'axes.edgecolor':INK,'xtick.color':INK,'ytick.color':INK,
             'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':8.6,
             'legend.columnspacing':1.15,'legend.handlelength':2.,'axes.labelpad':5,
             'pdf.fonttype':42,'text.color':INK,'lines.markeredgewidth':1.1}
    with plt.rc_context(style):
        fig, axes = plt.subplots(rows,cols,figsize=(4.85*cols,3.95*rows),layout='constrained')
        axes = np.atleast_1d(axes).ravel()
        if name=='s41':
            geometry(axes)
        for j,(ax,(xl,yl,scales)) in enumerate(zip(axes,labels)):
            p = 'abcd'[j]
            if 'x' in scales:
                ax.set_xscale('log')
            if 'y' in scales:
                ax.set_yscale('log')
            ax.set(xlabel=xl,ylabel=yl)
            ax.grid(color='#d5dfe4',linewidth=.6)
            if name!='s41':
                panel(ax,name,p,lines,points)
            if len(axes)>1:
                text = f'({p})'
                if name in ('s31','s42'):
                    text += '   $K=64$' if j==0 else '   $K=256$'
                if name=='s45':
                    text += '   Absolute gap' if j==0 else '   Gap divided by FC outage'
                ax.set_title(text,loc='left',size=11,weight='bold',pad=7)
            handles, entries = ax.get_legend_handles_labels()
            if entries:
                columns = 3 if len(entries)>4 else min(3,len(entries))
                if max(map(len,entries))>12 or len(entries)==4:
                    columns = min(2,len(entries))
                ax.legend(loc='upper center',bbox_to_anchor=(.5,-.26),ncol=columns,borderaxespad=0)
        fig.savefig(path,bbox_inches='tight',pad_inches=.1,metadata={'Creator':None,'Producer':None})
        plt.close(fig)
