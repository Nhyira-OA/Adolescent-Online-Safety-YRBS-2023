import pandas as pd, numpy as np, patsy, statsmodels.api as sm
from scipy.stats import t, f
from pathlib import Path
p=next((Path(__file__).resolve().parents[1] / 'data').glob('*.dat'))
cols={'sex':(18,18),'grade':(19,19),'identity':(95,95),'school':(201,201),'bully':(202,202),'frequent':(257,257),'weight':(388,397),'stratum':(398,400),'psu':(401,406),'race':(414,415)}
d=pd.read_fwf(p,colspecs=[(a-1,b) for a,b in cols.values()],names=list(cols))
for c in ['school','bully','frequent']: d[c]=d[c].map({1:1,2:0})
print('N',len(d),'design',d.groupby('stratum').psu.nunique().to_dict()); print(d.identity.value_counts(dropna=False)); print(d.isna().sum()); print(d.groupby(d.frequent.isna()).bully.apply(lambda x: np.average(x.dropna(),weights=d.loc[x.dropna().index,'weight'])))
for c in ['school','bully','frequent']:
 z=d.dropna(subset=[c]); print(c,np.average(z[c],weights=z.weight))
d['sex']=d.sex.where(d.sex.isin([1,2])); d['race']=d.race.where(d.race.isin(range(1,9))); d['minority']=d.identity.map({1:0,2:1,3:1,4:1,5:1}); d['race']=d.race.replace({7:6}); d['grade']=d.grade.where(d.grade.isin([1,2,3,4]));
# Taylor linearization, retaining zero scores for PSUs outside complete-case domain
psus=d[['stratum','psu']].drop_duplicates(); df=len(psus)-psus.stratum.nunique()
def fit(out,interaction):
 formula=out+' ~ frequent'+ (' * minority' if interaction else '')+' + C(sex) + C(grade) + C(race)'
 y,X=patsy.dmatrices(formula,d,return_type='dataframe'); z=d.loc[X.index]; w=z.weight.to_numpy(); x=X.to_numpy(); yy=y.to_numpy().ravel(); m=sm.GLM(yy,x,family=sm.families.Binomial(),freq_weights=w).fit(); mu=m.fittedvalues; bread=np.linalg.inv(x.T@((w*mu*(1-mu))[:,None]*x)); scores=x*(w*(yy-mu))[:,None]; s=pd.DataFrame(scores); s['stratum']=z.stratum.to_numpy(); s['psu']=z.psu.to_numpy(); s=s.groupby(['stratum','psu']).sum().reindex(pd.MultiIndex.from_frame(psus),fill_value=0); meat=np.zeros((x.shape[1],x.shape[1]));
 for _,g in s.groupby(level=0):
  a=g.to_numpy(); a=a-a.mean(axis=0); meat+=len(a)/(len(a)-1)*a.T@a
 V=bread@meat@bread; b=m.params; crit=t.ppf(.975,df)
 def contrast(v):
  est=v@b; se=np.sqrt(v@V@v); return np.exp([est,est-crit*se,est+crit*se]),2*t.sf(abs(est/se),df)
 print('\n',formula,'N',len(z),'df',df); v=np.zeros(len(b)); v[X.columns.get_loc('frequent')]=1; print('frequent',contrast(v));
 if interaction:
  j=X.columns.get_loc('frequent:minority'); u=np.zeros(len(b)); u[j]=1; print('interaction',contrast(u)); print('minority OR',contrast(v+u)); print(pd.crosstab([z.minority,z.frequent],z[out]));
  for g in [0,1]:
   for e in [0,1]:
    zz=z.copy(); zz['minority']=g; zz['frequent']=e; xx=np.asarray(patsy.build_design_matrices([X.design_info],zz)[0]); pred=1/(1+np.exp(-xx@b)); grad=np.average(xx*(pred*(1-pred))[:,None],axis=0,weights=w); se=np.sqrt(grad@V@grad); avg=np.average(pred,weights=w); print('standardized probability',g,e,avg,avg-crit*se,avg+crit*se)
 return
fit('bully',False); fit('bully',True); fit('school',True); d=d.dropna(subset=['minority']); fit('bully',False)
