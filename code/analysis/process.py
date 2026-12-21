"""Generate the authoritative records and collated evidence from checkpoint JSON."""
from esa import *
import csv,math,collections,itertools,sys
from metrics import *
from sweep import design
def read(path):return json.loads(Path(path).read_bytes())
def write(path,data):atomic(Path(path),json.dumps(data,indent=1,allow_nan=False).encode())
def table(path,rows):
    with open(path,'w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def numbers(x):return [float(i) if np.isfinite(i) else None for i in x]
def runlog(tag,d,path):
    p=d['params']
    return dict(run_id=d['id'],parent_chunk_id=tag,stage=3,experiment=tag,boundary=p['bc'],initial_condition=p['flow'],Re=p['Re'],
    Nx=p['Nx'],Ny=p['Ny'],U_ref=p['u_ini'],U_lid=p['d'],Mach=p['Ma'],tau=p['tau'],T=p['T'],Nmax=p['Nmax'],truncation_convention=p['degree'],
    session='qeqc-esa-'+tag,start_IST=d['start'],end_IST=d['end'],elapsed_seconds=d['seconds'],status=d['status'],code_hash=p['engine'],parameter_hash=d['parameter_hash'],
    output_path=str(path),checksum=digest(path),failure_reason=d.get('fail'),notes='Nonlinear plus all joint orders')
def main():
    raw={};log=[];errors=[];by=collections.defaultdict(list);groups={}
    for p in sorted(Path('data/raw').glob('*.json')):
        d=read(p);r=d['params'];tag=d['chunk']
        q=(r['flow'],r['bc'],r['Nx'],int(1/r['u_ini']),int(r['Re']))
        assert (d['status']=='ok' and d['params']==spec(q) and sha(serial({k:v for k,v in d.items() if k!='checksum'}))==d['checksum']) or (d['status']!='ok' and r==spec(q) and sha(serial({k:v for k,v in d.items() if k!='checksum'}))==d['checksum'])
        assert jobid(q)==d['id']==p.stem and p.stem not in raw
        raw[p.stem]=d;log.append(runlog(tag,d,p))
        for group in ([tag,'combined'] if tag in ['primary','refine'] else [tag]):
            key=group+'/'+r['flow']+'/'+r['bc']
            by[key].append(d)
        if d['status']=='ok':
            for k in range(12):
                errors.append(dict(run=p.stem,study=tag,flow=r['flow'],bc=r['bc'],Re=r['Re'],K=k+1,
                 **{a:d[a][k] for a in ('eps_max','argmax','eps_end','eps_mean','eps_late','eps_early')}))
    for tag in {x['experiment'] for x in log}:
        assert {x['run_id'] for x in log if x['experiment']==tag}=={jobid(q) for q in design(tag)}
    table('data/error_by_order.csv',errors);table('data/run_manifest.csv',log)
    TH=[];SH=[];derived={};slopes=[]
    limits={}
    for key,items in by.items():
        prefix=key[:-1]
        for item in items:
            if item['status']!='ok':limits[prefix]=min(limits.get(prefix,1e9),item['params']['Re'])
    for key,items in sorted(by.items()):
        items=[d for d in items if d['params']['Re']<limits.get(key[:-1],1e9)]
        group,f,h=key.split('/');items.sort(key=lambda d:d['params']['Re'])
        R=[int(d['params']['Re']) for d in items]
        src=[d['id'] for d in items];base=dict(group=group,flow=f,bc=h)
        groupdata=dict(Re=R,runs=src,invalid=[d['id'] for d in items if d['status']!='ok'])
        for agg in ['eps_max','eps_mean','eps_late','eps_end','eps_early']:
            E=[d.get(agg,[None]*12) for d in items]
            t,v,fit,opt=summarise(R,E)
            if groupdata['invalid']:
                for a in t.values():
                    a['invalid']=groupdata['invalid']
                    a['qualification']='numerical instability, coverage restricted'
            groupdata[agg]=dict(thresholds=t,optimal=opt,log_values={k:numbers(x) for k,x in v.items()},rms={k:numbers(x) for k,x in fit.items()})
            for k,x in t.items():
                TH.append(dict(**base,aggregation=agg,criterion=k,kind=x['kind'],lo=x['lo'],hi=x['hi'],marginal=x['marginal'],driver=x.get('driver'),
                    persistent=x['persistent'],upward=x['crossings'],gaps=x['gaps'],coverage=x.get('coverage'),invalid=groupdata['invalid']))
            if agg=='eps_max':
                for j,s in enumerate(src):
                    slopes.append(dict(run=s,opt=opt[j],**{k:numbers(x)[j] for k,x in v.items()},**{k+'_rms':numbers(x)[j] for k,x in fit.items()}))
        groups[key]=groupdata
    for key,x in groups.items():
        group,f,h=key.split('/')
        if h!='P':continue
        for a,b in [('P','W'),('P','D'),('W','D')]:
            for agg in ('eps_max','eps_mean','eps_late','eps_end','eps_early'):
                for k in primary:
                    aa,bb=[groups[key[:-1]+c][agg]['thresholds'][k] for c in (a,b)]
                    s=shift(aa,bb);l=s['lower'] or [None,None];u=s['upper'] or [None,None]
                    SH.append(dict(group=group,flow=f,aggregation=agg,criterion=k,contrast=b+'-'+a,Re_lower=l[0],Re_upper=u[0],
                        pct_lower=l[1],pct_upper=u[1],direction=s['direction'],marginal=aa['marginal'] or bb['marginal']))
    table('data/thresholds.csv',TH);table('data/threshold_shifts.csv',SH);table('data/derived/slope_and_ratio_logs.csv',slopes)
    write('data/derived/criteria.json',groups)
    principal={k:dict(Re=v['Re'],runs=v['runs'],invalid=v['invalid'],**{name:v['eps_max']['thresholds'][name] for name in primary}) for k,v in groups.items()}
    overall={k:max((d['diagnostics'][k],d['id']) for d in raw.values() if d['status']=='ok') for k in ['max_mass','mass_fraction','max_momentum_residual','max_speed','max_density']}
    ten=read('data/validation/tensor.json')
    stats={k:max(max(d[k]) for d in ten) for k in ['pop','velocity','fixed_gap']}
    stats['smallest_signal']=min(max(d['truncation']) for d in ten);stats['count']=len(ten)
    stats['restK2']=next(d for d in ten if d['flow']=='rest' and d['K']==2 and d['nx']==3)
    stats['randomK2']=next(d for d in ten if d['d']<0 and d['K']==2 and d['nx']==3)
    results=dict(metadata=dict(script='code/analysis/process.py',units='Lattice units. Re and velocity errors/U dimensionless. Shifts in Re and percent.',
        raw='data/raw/<run>.json',precision='float64, JSON round trip. Thresholds (lo,hi], shifts open both ends. null means unknown endpoint.',
        definitions='eps_max spatial mean Euclidean/U then maximum. See metrics.py and derivation. Each group includes ordered source IDs. Derived thresholds from these runs only.',
        scope='Empirical sampled finite degree through 12 at one advection time. Only primary is original grid P/W/D, combined includes refinement.',
        validation='data/validation/{tensor,ghia,speed}.json. Benchmark external Ghia I-II, coordinates transcribed as reported.',
        historical='Jackfruit historical targets in logs/verification/history.csv. Orange pp. 1 and 3. Direct literature facts in references.md.'),
        thresholds=principal,shifts=[x for x in SH if x['aggregation']=='eps_max'],maxima=overall,tensor=stats,
        benchmark=read('data/validation/ghia.json'),tests=[read('logs/tests/'+k+'.json') for k in ('original','new')],
        simulations=len(log),failures=[d['id'] for d in raw.values() if d['status']!='ok'],floor=EPS_FLOOR,ratio=MARGINAL_RATIO,
        runs={s:{k:v for k,v in d.items() if k in ('params','eps_max','argmax','diagnostics','status','fail')} for s,d in raw.items()})
    write('data/numbers.json',results)
    write('logs/verification/stats.json',{k:v for k,v in results.items() if k in ('tensor','maxima','failures','simulations')})
    for f in ['mix_05','tg','dipole_lit']:
        for r in jobs.RE_FREE:
            path=Path('data/validation/'+f+'_'+str(r)+'.json')
            if not path.exists():continue
            d=read(path);p=d['p'];pilot=d['start']=='pilot'
            assert d['check']==sha(json.dumps(d['r']).encode())
            log.append(dict(run_id=path.stem,parent_chunk_id='pilot' if pilot else f,stage=0,experiment='regression',boundary='P',
             initial_condition=f,Re=r,Nx=64,Ny=64,U_ref=1/64,U_lid=0,Mach=np.sqrt(3)/64,tau=p['tau'],T=p['T'],Nmax=12,
             truncation_convention='unforced',session='qeqc-esa-'+('pilot' if pilot else f),start_IST=d['start'],end_IST=d['end'] if not pilot else 'pilot',
             elapsed_seconds=d['seconds'],status=d['r']['status'],code_hash=d['code'],parameter_hash=d['par'],output_path=str(path),checksum=digest(path)))
    if Path('logs/sessions/ledger.csv').exists():
        for i,row in enumerate(csv.reader(Path('logs/sessions/ledger.csv').read_text(encoding='utf-8-sig').splitlines())):
            if len(row)<5:continue
            log.append(dict(run_id='session-'+str(i),parent_chunk_id=row[2],session=row[3],start_IST=row[0],end_IST=row[1],status=row[4],notes='CLI logical job'))
    table('run_log.csv',log)
if __name__=='__main__':main()

