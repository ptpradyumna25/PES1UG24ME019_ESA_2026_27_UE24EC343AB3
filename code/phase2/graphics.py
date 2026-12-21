import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelsize':9,'axes.edgecolor':'#4a5660'})
def save(f,n):
 for ext in ['pdf','png']:f.savefig(folder/(n+'.'+ext),bbox_inches='tight',dpi=330,pad_inches=.04)
 plt.close(f)
src=Path(cfg.get('src','phase2/audit3'))
def get(n):return pd.read_csv(src/(n+'.csv'),float_precision='round_trip')
T=get('criteria');M=get('regions')
A=T.query("study=='drive3' and metric=='mean' and window=='elapsed'")
palette=['#006fa5','#d45000','#00816b','#8853a6','#555d70']
names=['W','a25','a50','a75','D']
def panel(ax,q,criterion,keys,ylabels,title):
 for j,(name,c) in enumerate(keys):
  row=q[(q['case']==name)&(q.criterion==criterion)&(q.window==c)].iloc[0]
  l,r=row.lo,row.hi
  assert row.status=='finite'
  color=palette[j%5]
  ax.plot([l,r],[j,j],lw=2.5,c=color)
  ax.plot(l,j,'o',mfc='white',ms=4,mec=color)
  ax.plot(r,j,'o',ms=4,c=color)
  ax.annotate(f'({l:g}, {r:g}]',(r,j),xytext=(6,0),textcoords='offset points',va='center',fontsize=8)
 ax.set_yticks(range(len(keys)),ylabels);ax.invert_yaxis()
 ax.grid(axis='x',alpha=.18);ax.set_xlabel('Reference Reynolds number')
 ax.set_title(title);ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
f,axs=plt.subplots(1,2,figsize=(6.8,2.55),layout='constrained')
for ax,k,title,lim in zip(axs,['T12','tail'],['a   First pair','b   Orders 8–12'],[(166,186),(20,244)]):
 panel(ax,A,k,[(h,'elapsed') for h in names],['0','0.25','0.50','0.75','1'],title)
 ax.set_xlim(*lim)
axs[0].set_ylabel('Lid speed / reference speed')
save(f,'strength')
f,axs=plt.subplots(1,2,figsize=(6.8,2.6),layout='constrained')
for ax,k,title,lim in zip(axs,['T12','tail'],['a   First pair','b   Orders 8–12'],[(110,225),(0,338)]):
 panel(ax,T.query("study=='horizon' and metric=='mean'"),k,[(h,str(t)) for t in [2048,4096,8192,16384] for h in 'PD'],[s+'  '+h for s in ['0.5','1','2','4'] for h in 'PD'],title)
 ax.set_xlim(*lim)
axs[0].set_ylabel('Crossing times and case')
save(f,'horizons')
f,axs=plt.subplots(1,2,figsize=(6.8,2.85),layout='constrained')
for ax,field,title in zip(axs,['share12','coefficient12'],['a   Share of error (%)','b   Mean coefficient magnitude / U']):
 for j,(h,name) in enumerate(zip(['W','a50','D','fast','slow'],['W','Half speed','D','Short ramp','Long ramp'])):
  z=M.query("case==@h and Re==100 and width64==4 and region=='lid' and t<=1").sort_values('t')
  assert len(z)==16
  ax.plot(z.t,z[field]*(100 if field=='share12' else 1),['o-','s--','^-','D:','v-.'][j],ms=3,lw=1.25,c=palette[j],label=name)
 ax.set(xlabel='Time / crossing time',title=title);ax.grid(alpha=.15)
axs[0].legend(loc='best',fontsize=7,frameon=False,ncol=2);axs[1].set_yscale('log')
save(f,'development')
f,axs=plt.subplots(1,3,figsize=(7,2.65),layout='constrained',sharey=True)
for ax,r in zip(axs,[33,34,100]):
 for i,reg in enumerate(['lid','corner','ordinary','interior']):
  z=M.query("case=='D' and Re==@r and width64==4 and region==@reg").sort_values('t')
  ax.plot(z.t,z.share12/z.area,['o-','s--','^-','D:'][i],ms=2.5,c=palette[i],label=reg.capitalize())
 ax.set_yscale('log');ax.axhline(1,color='grey',lw=.6);ax.set_title('Re = '+str(r));ax.set_xlabel('Time / crossing time')
axs[0].set_ylabel('Error share / area fraction');axs[1].legend(fontsize=7,frameon=False)
save(f,'regions')
with open(folder/'strength.tex','w') as out:
 print(r'\begin{tabular}{crrrrr}\toprule $d/U$ & $T_{12}$ & First & All & $\Gamma$ & Tail\\\midrule',file=out)
 for j,h in enumerate(names):
  labels=[]
  for k in ['T12','first','all','gamma5','tail']:
   x=A.query('case==@h and criterion==@k').iloc[0];assert x.status=='finite'
   labels.append(f'$({x.lo:g},{x.hi:g}]'+('^*' if x.marginal else '')+'$')
  print(str(j/4)+' & '+' & '.join(labels)+r'\\',file=out)
 print(r'\bottomrule\end{tabular}',file=out)

