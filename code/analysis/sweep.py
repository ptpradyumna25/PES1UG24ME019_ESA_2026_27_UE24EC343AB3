"""Design matrix for validation-independent production. Keep named analyses distinct."""
from esa import *
from metrics import *
import concurrent.futures,subprocess,sys,traceback,platform,resource
def design(tag):
    grid=jobs.RE_FREE
    if tag=='primary':return [('mix_05',h,64,64,r) for r in grid for h in 'PWD']
    if tag=='compatible':return [('smooth',h,64,64,r) for r in grid for h in 'PWD']
    if tag=='mach':return [('mix_05',h,64,128,r) for r in grid for h in 'PWD']
    if tag=='coarse':return [('mix_05',h,32,64,r) for r in grid for h in 'PWD']
    if tag=='support':return [(f,h,64,64,r) for f in ('tg','dipole_lit','rest') for r in grid for h in ('D' if f=='rest' else 'PWD')]
    return [tuple(q) for q in json.loads(Path('code/analysis/'+tag+'.json').read_text())]
def compute(tag):
    build();rows=design(tag)
    report=dict(start=stamp(),tag=tag,code=code,flags=flags,compiler=subprocess.getoutput('g++ --version').splitlines()[0],python=sys.version,numpy=np.__version__,platform=platform.platform(),cpu=os.cpu_count(),expected=[jobid(q) for q in rows])
    with concurrent.futures.ProcessPoolExecutor(6) as pool:
        report['actual']=list(pool.map(run,rows))
    report.update(end=stamp(),workerRSS=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    atomic(Path('logs/verification/'+tag+'.json'),serial(report))
    summary={}
    for f,h,n,v in sorted({q[:4] for q in rows}):
        records=[json.loads(Path('data/raw/'+jobid(q)+'.json').read_bytes()) for q in sorted(rows) if q[:4]==(f,h,n,v)]
        times=[d['seconds'] for d in records]
        t,_,_,_=summarise([d['params']['Re'] for d in records],[d.get('eps_max',[None]*12) for d in records])
        summary[jobid((f,h,n,v))]=dict(seconds=sum(times),bad=[d['id'] for d in records if d['status']!='ok'],
                brackets={k:[t[k]['kind'],t[k]['lo'],t[k]['hi'],t[k]['marginal']] for k in primary})
    atomic(Path('logs/verification/'+tag+'-brief.json'),serial(summary))
if __name__=='__main__':
    try:compute(os.environ['JOB'])
    except Exception:Path('logs/verification/'+os.environ['JOB']+'.err').write_text(traceback.format_exc());raise
