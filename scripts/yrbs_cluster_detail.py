from pathlib import Path
import pandas as pd,numpy as np,statsmodels.formula.api as smf,statsmodels.api as sm
p=next((Path(__file__).resolve().parents[1] / 'data').glob('*.dat'))
cols={'sex':(18,18),'grade':(19,19),'identity':(95,95),'bully':(202,202),'frequent':(257,257),'weight':(388,397),'stratum':(398,400),'psu':(401,406),'race':(414,415)}
d=pd.read_fwf(p,colspecs=[(a-1,b) for a,b in cols.values()],names=list(cols)); d['bully']=d.bully.map({1:1,2:0});d['frequent']=d.frequent.map({1:1,2:0});d['race']=d.race.replace({7:6});d['status']=np.where(d.identity.isna(),'missing',np.where(d.identity==6,'not understood','valid')); z=d.dropna(subset=['sex','grade','race','bully','frequent']).copy();z=z[z.sex.isin([1,2])&z.grade.isin([1,2,3,4])&z.race.isin(range(1,9))];
def summary(g):
 return pd.Series({'n':len(g),'weight':g.weight.sum(),'bully_pct':100*np.average(g.bully,weights=g.weight),'max_weight':g.weight.max()})
g=z[(z.stratum==300)&(z.psu==572882)];print('cluster raw',len(d[(d.stratum==300)&(d.psu==572882)]));print(g.groupby(['status','frequent']).apply(summary));print('cluster weights',g.weight.sum(),z.weight.sum());print('cluster unweighted',pd.crosstab([g.status,g.frequent],g.bully));print('all missing identity less frequent',z[(z.status=='missing')&(z.frequent==0)].groupby(['stratum','psu']).weight.sum().sort_values(ascending=False).head()); print('missing exposure entire PSU',d.groupby(['stratum','psu']).frequent.transform('count').eq(0).sum()); print('cluster raw identity',d[(d.stratum==300)&(d.psu==572882)].identity.value_counts(dropna=False))
