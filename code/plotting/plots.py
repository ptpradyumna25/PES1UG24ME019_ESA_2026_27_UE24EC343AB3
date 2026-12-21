from process import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import pandas as pd
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelsize':9})
cols=['#0072B2','#D55E00','#008263'];bc='PWD'
S=Path('final_paper/source')
for folder in ['figures','tables','generated']:(S/folder).mkdir(parents=True,exist_ok=True)
def save(fig,key):
    for ext in ['pdf','png']:fig.savefig('figures/'+key+'.'+ext,dpi=330,bbox_inches='tight',pad_inches=.035)
    shutil.copy('figures/'+key+'.pdf',S/'figures')
    plt.close(fig)
def dump(key,items):
    table('figures/source_data/'+key+'.csv',items)
import shutil
n=read('data/numbers.json');g=n['benchmark']
fig,axes=plt.subplots(1,2,figsize=(6.35,1.85),layout='constrained')
rows=[]
for ax,k,label in zip(axes,'uv',['Vertical centreline','Horizontal centreline']):
    x=g[k];ax.plot(g['grid'],x['profile'],color=cols[2],lw=1.6,label='LBM')
    ax.plot(x['coord'],x['ref'],'o',mfc='white',mec='#203447',ms=3.5,label='Ghia et al.')
    ax.set(xlabel='y/L' if k=='u' else 'x/L',ylabel=k+'/U',title=label);ax.axhline(0,lw=.5,color='gray')
    for kind,coords,values in [('reference',x['coord'],x['ref']),('simulation',g['grid'],x['profile'])]:
        rows.extend([dict(component=k,source=kind,coordinate=a,value=b) for a,b in zip(coords,values)])
axes[0].legend(frameon=False,fontsize=8,loc='upper left')
save(fig,'profiles');dump('profiles',rows)
e=pd.read_csv('data/error_by_order.csv',float_precision='round_trip')
e=e[e.study=='primary'];e.to_csv('figures/source_data/order.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(6.35,2.35),layout='constrained',sharey=True)
for ax,h,color,label in zip(axs,bc,cols,['Periodic','Fixed walls','Moving lid']):
    for k,style,m in zip([1,2,5,12],['-','--','-.',':'],['o','s','^','D']):
        a=e[(e.bc==h)&(e.K==k)].sort_values('Re')
        ax.loglog(a.Re,a.eps_max,ls=style,c=color,marker=m,ms=3,mfc='white',markevery=3,lw=1.15,label=str(k))
    ax.set(title=h+'   '+label,xlabel='Re');ax.set_xticks([25,100,400,1600],['25','100','400','1600']);ax.grid(axis='y',alpha=.25)
axs[0].set_ylabel(r'$E_K$')
fig.legend([Line2D([],[],color='.2',linestyle=l,marker=m,mfc='white',ms=4) for l,m in zip(['-','--','-.',':'],'os^D')],['K = 1','2','5','12'],ncol=4,frameon=False,loc='outside upper center')
save(fig,'order')
labels=['1 to 2','First','All','Slope','Tail']
keys=['T12','first','all','gamma5','tail']
names=[r'$T_{12}$',r'$T_{\rm first}$',r'$T_{\rm all}$',r'$T_\Gamma$',r'$T_{\rm tail}$']
def bracket(z):
    a,b=z['lo'],z['hi']
    s=f'({a:g},{b:g}]' if a and b else f'>{a:g}' if a else f'<{b:g}' if b else '?'
    return '$'+s+(r'^{*}' if z['marginal'] else '')+'$'
def interval(a,b):
    def fmt(x,lower):
        return f'{(math.floor(round(x*10,10)) if lower else math.ceil(round(x*10,10)))/10:g}'
    return '$'+('('+fmt(a,True)+','+fmt(b,False)+')' if a!=None and b!=None else '>'+fmt(a,True) if a!=None else '<'+fmt(b,False) if b!=None else '?')+'$'
def export(key,head,rows):
    table('tables/'+key+'.csv',[dict(zip(head,row)) for row in rows])
    tex=r'\begin{tabular}{l'+'r'*(len(head)-1)+r'}\toprule '+' & '.join(head)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(r)+r'\\' for r in rows)+r'\bottomrule\end{tabular}'
    Path('tables/'+key+'.tex').write_text(tex);shutil.copy('tables/'+key+'.tex',S/'tables')
def entry(group,h,k):
    return n['thresholds'][group+'/'+('smooth' if group=='compatible' else 'mix_05')+'/'+h][k]
main='combined' if 'refine/mix_05/P' in n['thresholds'] else 'primary'
rows=[];sh=[];fig,axes=plt.subplots(1,2,figsize=(6.35,2.25),layout='constrained')
for i,k in enumerate(keys):
    rows.append([names[i]]+[bracket(entry(main,h,k)) for h in bc])
    z=[next(s for s in n['shifts'] if s['group']==main and s['criterion']==k and s['contrast']==v) for v in ['W-P','D-P','D-W']]
    sh.append([names[i]]+[interval(a['pct_lower'],a['pct_upper']) for a in z])
    for j,(h,c,m) in enumerate(zip(bc,cols,'os^')):
        t=entry(main,h,k);a,b=t['lo'],t['hi'];y=4-i+.22*(1-j)
        for ax,l,r in [(axes[0],a,b),(axes[1],z[j]['pct_lower'],z[j]['pct_upper'])]:
            if l is None or r is None:continue
            ax.plot([l,r],[y,y],c=c,lw=2);ax.plot(l,y,m,color=c,ms=3,mfc='white');ax.plot(r,y,m,color=c,ms=3,mfc=c if ax==axes[0] else 'white')
for ax,titles in zip(axes,[bc,['W–P','D–P','D–W']]):
    ax.set_yticks(range(5),labels[::-1]);ax.grid(alpha=.18);ax.set_ylim(-.5,4.65)
    ax.legend([Line2D([],[],color=c,marker=m,ms=4) for c,m in zip(cols,'os^')],titles,frameon=False,ncol=3,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1),columnspacing=.7,handlelength=1.3)
axes[0].set_xlabel('Threshold Re');axes[1].set_xlabel('Threshold shift (%)');axes[1].axvline(0,c='.45',lw=.7)
save(fig,'bounds')
export('threshold',['Criterion','P','W','D'],rows)
export('shift',['Criterion','W vs P','D vs P','D vs W'],sh)
dump('bounds',[s for s in n['shifts'] if s['group']==main])
r=[]
for group in ['primary','compatible','mach','coarse','fine','combined']:
    if group+'/mix_05/P' not in n['thresholds'] and group!='compatible':continue
    for h in bc:r.append([group+' '+h]+[bracket(entry(group,h,k)) for k in keys])
export('sensitivity',['Scan']+names,r)
fig,axs=plt.subplots(1,3,figsize=(6.35,2.25),layout='constrained',sharey=True);rows=[]
for ax,R in zip(axs,[100,141,283]):
    for h,c,m in zip(bc,cols,'os^'):
        a=e[(e.bc==h)&(e.Re==R)].sort_values('K')
        ax.semilogy(a.K,a.eps_max,c=c,marker=m,mfc='white',ms=3,label=h)
    ax.set(title='Re = '+str(R),xlabel='Order K',xticks=[1,4,8,12]);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel(r'$E_K$');axs[0].legend(frameon=False,fontsize=8)
save(fig,'shape')


