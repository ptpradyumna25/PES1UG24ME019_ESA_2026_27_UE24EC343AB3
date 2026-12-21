import os,sys,zipfile,subprocess,hashlib,json,traceback,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
os.chdir('/content')
with zipfile.ZipFile('in.zip') as z:z.extractall()
sys.path[:0]=['/content/code/src','/content/code/analysis','/content/code/audit','/content/phase2']
from esa import *
cfg=json.loads(Path('phase2/config.json').read_text())
tag=cfg['tag']
folder=Path('phase2')/tag
folder.mkdir(exist_ok=True)
def archive():
 with zipfile.ZipFile('new.zip','w',8) as z:
  files=[p for p in folder.rglob('*') if p.is_file() and p.suffix!='.part']
  for p in files:z.write(p)
  z.writestr('phase2/'+tag+'.sha256',''.join(digest(p)+'  '+str(p)+'\n' for p in sorted(files)))
 os.replace('new.zip','out.zip')
try:
 print(stamp(),cfg,os.cpu_count(),flush=True)
 atomic(folder/'design.json',serial(cfg))
 exec(Path('phase2/'+cfg['script']+'.py').read_text())
 atomic(folder/'success.txt',stamp().encode())
except Exception:
 atomic(folder/'failure.txt',traceback.format_exc().encode());traceback.print_exc()
finally:archive()

