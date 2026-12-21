"""From pack root on authorised CPU. Writes only a new displays directory."""
from pathlib import Path
import sys, shutil, os, zipfile
root=Path.cwd()
assert (root/'evidence/integrated/criteria.csv').exists()
out=root/'displays';out.mkdir()
for p in ['src','analysis','plotting']:sys.path.insert(0,str(root/'code'/p))
os.environ['MPLBACKEND']='Agg'
os.chdir(out)
Path('figures/source_data').mkdir(parents=True)
Path('tables').mkdir()
Path('data').mkdir()
for name in ['numbers.json','error_by_order.csv']:shutil.copy(root/'evidence/data'/name,'data')
from plots import *
root=Path.cwd().parent
from matplotlib.colors import LogNorm
fig,axs=plt.subplots(1,3,figsize=(6.35,2.17),layout='constrained')
for ax,h in zip(axs,bc):
 field=np.loadtxt(root/f'figures/source_data/map{h}.csv',delimiter=',')
 im=ax.imshow(field,origin='lower',extent=(0,1,0,1),norm=LogNorm(1e-6,1e2),cmap='magma',interpolation='none')
 ax.set(xlabel='x/L',title=h,xticks=[0,.5,1],yticks=[0,.5,1])
axs[0].set_ylabel('y/L');fig.colorbar(im,ax=axs,shrink=.86,label='Local error / U',extend='both')
save(fig,'maps')
folder=out/'additional';folder.mkdir()
src0=out/'integrated';src0.mkdir()
shutil.copy(root/'evidence/integrated/criteria.csv',src0)
shutil.copy(root/'evidence/integrated/regions.csv',src0)
cfg={'src':str(src0)}
exec((root/'code/phase2/graphics.py').read_text())

