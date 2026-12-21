import psutil
assert psutil.virtual_memory().available > 4*1024**3
import os,subprocess
os.chdir('/content')
for f in ['esa.done','out.zip']:
 if os.path.exists(f):os.remove(f)
cmd='nohup bash -c "python -u /content/worker.py; echo finished > /content/esa.done" > /content/esa.log 2>&1 &'
subprocess.run(['bash','-c',cmd],check=True)


