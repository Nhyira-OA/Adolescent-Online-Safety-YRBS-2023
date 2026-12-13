from pathlib import Path
import pandas as pd,numpy as np,statsmodels.formula.api as smf,statsmodels.api as sm
p=next((Path(__file__).resolve().parents[1] / 'data').glob('*.dat'))
cols={'sex':(18,18),'grade':(19,19),'identity':(95,95),'bully':(202,202),'frequent':(257,257),'weight':(388,397),'stratum':(398,400),'psu':(401,406),'race':(414,415)}
d=pd.read_fwf(p,colspecs=[(a-1,b) for a,b in cols.values()],names=list(cols)); d['bully']=d.bully.map({1:1,2:0});d['frequent']=d.frequent.map({1:1,2:0});d['race']=d.race.replace({7:6});d['status']=np.where(d.identity.isna(),'missing',np.where(d.identity==6,'not understood','valid')); z=d.dropna(subset=['sex','grade','race','bully','frequent']).copy();z=z[z.sex.isin([1,2])&z.grade.isin([1,2,3,4])&z.race.isin(range(1,9))];
def summary(g):
 return pd.Series({'n':len(g),'weight':g.weight.sum(),'bully_pct':100*np.average(g.bully,weights=g.weight),'max_weight':g.weight.max()})
print(z.groupby(['status','frequent']).apply(summary).to_string());print('weight quantiles',z.weight.quantile([0,.5,.95,.99,.999,1])); print('top weights');print(z.weight.nlargest(12).to_list());
f='bully ~ frequent + C(sex) + C(grade) + C(race)'
def fit(g):return np.exp(smf.glm(f,g,family=sm.families.Binomial(),freq_weights=g.weight).fit().params['frequent'])
print('full',fit(z),'valid',fit(z[z.status=='valid']),'exclude missing',fit(z[z.status!='missing']),'exclude not understood',fit(z[z.status!='not understood']));print('leave one PSU out'); results=[]
for (s,p),g in z.groupby(['stratum','psu']):
 r=fit(z.drop(g.index));results.append((s,p,len(g),r))
print(sorted(results,key=lambda x:x[3])[:5]);print(sorted(results,key=lambda x:x[3])[-5:]);
print('missing exposure by PSU'); print(d.groupby(['stratum','psu']).frequent.agg(['size','count']).assign(missing=lambda x:1-x['count']/x['size']).sort_values('missing',ascending=False).head(15))
