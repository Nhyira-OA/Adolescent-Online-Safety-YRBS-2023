import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np, matplotlib.pyplot as plt, statsmodels.api as sm,patsy
from pathlib import Path
p=Path(__file__).resolve().parents[1]; o=p/'figures'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
 for ext in ['png','pdf']: fig.savefig(o/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
 plt.close(fig)
r=pd.read_csv(p/'results'/'R_prevalence_ratio_results.csv'); labels=['Full analytical sample','Valid identity responses','Additional identity adjustment','Exclude influential cluster']; y=np.arange(4)[::-1]; fig,ax=plt.subplots(figsize=(8,3.6)); ax.errorbar(r.PR,y,xerr=[r.PR-r.Lower,r.Upper-r.PR],fmt='o',capsize=4);ax.axvline(1,ls='--',color='gray');ax.set_yticks(y,labels);ax.set_xlim(.45,2.5);ax.set_xlabel('Adjusted prevalence ratio (95% CI)');ax.set_title('Sensitivity to analytical sample and model specification',loc='left',weight='bold');
for i,row in r.iterrows(): ax.text(2.48,y[i],f'{row.PR:.2f} ({row.Lower:.2f}–{row.Upper:.2f})',ha='right',va='bottom',fontsize=9)
fig.text(.01,.01,'Source: 2023 National YRBS; survey-weighted modified Poisson models.\nAll models adjust for sex, grade and race/ethnicity; third also adjusts for grouped sexual identity.',fontsize=8);fig.subplots_adjust(bottom=.25);save(fig,'01_prevalence_ratios')
a=np.array([[.092793,.072587,.112999],[.147790,.137068,.158512],[.156946,.117828,.196064],[.231639,.197810,.265467]])*100
fig,ax=plt.subplots(figsize=(7,4));
for i,label in enumerate(['Less frequent','Frequent']):
 v=a[[i,i+2]];x=np.arange(2)+(i-.5)*.32;ax.bar(x,v[:,0],width=.30,label=label,yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],capsize=4)
ax.set_xticks([0,1],['Heterosexual','Grouped sexual minority / questioning']);ax.set_ylabel('Adjusted predicted probability (%)');ax.set_ylim(0,31);ax.legend(frameon=False);ax.set_title('Electronic bullying by social media use and sexual identity',loc='left',weight='bold',fontsize=11);fig.text(.01,.01,'Source: 2023 National YRBS; logistic interaction model, n = 13,123.\nCommon weighted covariate distribution; conditional delta-method 95% CIs (Python).\nInteraction p = 0.808 on odds-ratio scale; probabilities not separately validated in R.',fontsize=8);fig.subplots_adjust(bottom=.24);save(fig,'02_adjusted_probabilities');pd.DataFrame(a,columns=['percent','lower','upper']).assign(group=['heterosexual','heterosexual','grouped minority','grouped minority'],use=['less','frequent']*2).to_csv(o/'02_data.csv',index=False)
cols={'sex':(18,18),'grade':(19,19),'identity':(95,95),'bully':(202,202),'frequent':(257,257),'weight':(388,397),'stratum':(398,400),'psu':(401,406),'race':(414,415)}
d=pd.read_fwf(next((p/'data').glob('*.dat')),colspecs=[(a-1,b) for a,b in cols.values()],names=list(cols));d.bully=d.bully.map({1:1,2:0});d.frequent=d.frequent.map({1:1,2:0});d.race=d.race.replace({7:6});z=d[d.sex.isin([1,2])&d.grade.isin([1,2,3,4])&d.race.isin(range(1,9))].dropna(subset=['bully','frequent']);Y,X=patsy.dmatrices('bully ~ frequent + C(sex) + C(grade) + C(race)',z,return_type='dataframe');x=X.values;yy=Y.values.ravel();w=z.weight.values/10000;j=X.columns.get_loc('frequent');res=[]
for (s,k),g in z.groupby(['stratum','psu']):
 m=~z.index.isin(g.index);fit=sm.GLM(yy[m],x[m],family=sm.families.Binomial(),freq_weights=w[m]).fit();res.append((s,k,len(g),np.exp(fit.params[j])))
b=pd.DataFrame(res,columns=['stratum','psu','n_removed','OR']).sort_values('OR');b.to_csv(o/'03_data.csv',index=False);fig,ax=plt.subplots(figsize=(7,4));ax.scatter(np.arange(len(b))+1,b.OR,s=16);ax.axhline(1.03826034,color='gray',ls='--',label='Full sample OR = 1.04');ax.set_xlabel('Sampling units ranked by leave-one-out estimate');ax.set_ylabel('Adjusted odds ratio');ax.set_title('Influence of individual sampling units',loc='left',weight='bold');ax.legend(frameon=False,loc='upper left');ax.annotate(f'{b.OR.iloc[-1]:.2f}',(len(b),b.OR.iloc[-1]),xytext=(-35,-5),textcoords='offset points');fig.text(.01,.01,f'Source: 2023 National YRBS; {len(b)} sampling units with eligible records.\nEach point omits one unit; diagnostic point estimates only. No unit excluded from primary model.',fontsize=8);fig.subplots_adjust(bottom=.22);save(fig,'03_cluster_influence');print(b.tail(),len(b));r.to_csv(o/'01_data.csv',index=False)
