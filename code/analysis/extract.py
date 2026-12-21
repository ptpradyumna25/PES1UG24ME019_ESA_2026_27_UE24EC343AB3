import pandas as pd,json
from pathlib import Path
e=pd.read_csv('data/error_by_order.csv')
t=pd.read_csv('data/thresholds.csv')
s=pd.read_csv('data/threshold_shifts.csv')
r=pd.read_csv('data/derived/regions.csv');z=pd.read_csv('data/derived/snapshots.csv')
p=Path('logs/verification/facts.txt')
with p.open('w') as f:
 def show(d):print(d.to_string(index=False),file=f)
 show(t[t.criterion.isin(['T12','first','all','gamma5','tail']) & (t.aggregation=='eps_max') & ~t.group.isin(['refine'])].pivot(index=['group','flow','bc'],columns='criterion',values='hi').reset_index())
 show(s[(s.group=='combined')&(s.aggregation=='eps_max')].drop(columns=['flow','group','aggregation']))
 show(t[(t.group=='combined')&(t.aggregation=='eps_max') & t.criterion.isin(['p1','p2','p3','p4','tail','gamma5'])][['bc','criterion','lo','hi','marginal','upward','persistent','coverage']])
 show(t[(t.group=='combined')&t.criterion.isin(['T12','tail'])][['bc','aggregation','criterion','lo','hi']])
 show(e[(e.study=='primary')&e.Re.isin([100,141,283])&e.K.isin([1,2,5,12])][['bc','Re','K','eps_max','argmax']])
 show(r[(r.flow=='mix_05')&(r.step==4096)&(r.Re==100)&r.order.isin([2,12])][['bc','region','order','mean','share','term','gradient']])
 show(z[(z.flow=='mix_05')&(z.step==4096)&z.Re.isin([100,141,283])][['bc','Re','gradient','cancellation','negative_fraction','mean1','mean2','second','tail']])
 print(json.load(open('data/derived/walltrace.json')),file=f)
