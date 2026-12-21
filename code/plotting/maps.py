from plots import *
from matplotlib.colors import LogNorm
fig,axs=plt.subplots(1,3,figsize=(6.35,2.17),layout='constrained')
for ax,h in zip(axs,bc):
 p='data/spatial/mix_05-'+h+'-64-64-100.npz'
 field=np.load(p)['error4096'][11].T
 assert abs(field.mean()-pd.read_csv('data/derived/snapshots.csv').query("flow=='mix_05' and bc==@h and Re==100 and step==4096").iloc[0]['tail'])<1e-12
 np.savetxt('figures/source_data/map'+h+'.csv',field,delimiter=',')
 im=ax.imshow(field,origin='lower',extent=(0,1,0,1),norm=LogNorm(1e-6,1e2),cmap='magma',interpolation='none')
 ax.set(xlabel='x/L',title=h,xticks=[0,.5,1],yticks=[0,.5,1])
axs[0].set_ylabel('y/L');fig.colorbar(im,ax=axs,shrink=.86,label='Local error / U',extend='both')
save(fig,'maps')
a=pd.read_csv('data/derived/regions.csv')
n['spatial100']=a.query("flow=='mix_05' and Re==100 and step==4096 and order in (2,12)").to_dict('records')
n['trace']=read('data/derived/walltrace.json')
n['snapshots']=pd.read_csv('data/derived/snapshots.csv').to_dict('records')
n['independent']=read('logs/verification/independent.json')
n['direct']=read('data/validation/direct.json')
n['historic']=dict(orange='74-93 principal band (Orange p.1)',jack='logs/verification/history.csv')
n['rejected']=len(n['failures'])
n['valid']=n['simulations']-n['rejected']
write('data/numbers.json',n)
(S/'generated/numbers.tex').write_text('\n'.join(r'\newcommand{\%s}{%d}'%(k,n[key]) for k,key in [('Cases','simulations'),('Failed','rejected'),('Passed','valid')]))
for key in ['profiles','order','bounds','maps','shape']:
 assert Path('figures/'+key+'.pdf').stat().st_size>1000
for row in csv.DictReader(open('figures/source_data/order.csv')):
 assert float(row['eps_max'])==n['runs'][row['run']]['eps_max'][int(row['K'])-1]
Path('logs/verification/export.txt').write_text('Figure sources checked. Three maps checked by spatial means. Tables use direct criteria and shift records.')
