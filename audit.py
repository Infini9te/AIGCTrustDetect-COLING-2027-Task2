from models import *
from robust import objective
from scipy.sparse import csr_matrix
import pandas as pd
def check():
    rng=np.random.default_rng(31)
    x=csr_matrix(rng.normal(size=(60,8)).astype('f'))
    v=rng.normal(size=9)
    for alpha,tau in [(0,0),(1,0),(1,.18)]:
        def fun(w):return objective(w,x,alpha,tau)
        analytic=fun(v)[1];h=.002
        numeric=np.array([(fun(v+e*h)[0]-fun(v-e*h)[0])/(2*h) for e in np.eye(9)])
        err=np.linalg.norm(analytic-numeric)/np.linalg.norm(numeric)
        assert err<.001
        print('gradient',alpha,tau,err)
def router(g,dev=True):
    voc={}
    for lang in LANG:
        f=np.load(lang+'.fold.npy')
        rows=[r for r in g if r[0]==lang]
        voc[lang]=c.Counter(ch for i,r in enumerate(rows) if not dev or f[i]<4 for t in r[1:] for ch in t if ch.isalpha())
    return {ch:max(LANG,key=lambda l:voc[l][ch]) for ch in set().union(*voc.values())}
def route(t,table):
    count=c.Counter(table[ch] for ch in t if ch in table)
    return count.most_common(1)[0][0] if count else None
if __name__=='__main__':
    check()
    g=data();r=router(g);rows=[];desc=[]
    Path('dev_router.json').write_text(json.dumps(r))
    Path('router.json').write_text(json.dumps(router(g,False)))
    for lang in LANG:
        a=np.load(lang+'.npy').reshape(1000,6,-1)
        fold=np.load(lang+'.fold.npy')
        texts=[x[1:] for x in g if x[0]==lang]
        for i,part in enumerate(['development','holdout']):
            ii=np.flatnonzero((fold==4)==i)
            desc.append([lang,part,len(ii),sum(route(t,r)!=lang for j in ii for t in texts[j]),np.median(a[ii,0,0]),np.median(a[ii,1:,0])])
        a=a[fold<4];h=a[:,0];b=a[:,1:].mean(1)
        names=[view+k for view in ['raw_','clean_'] for k in style('')]
        for j,k in enumerate(names):
            d=b[:,j]-h[:,j]
            rows.append([lang,k,h[:,j].mean(),b[:,j].mean(),d.mean(),d.mean()/(d.std()+1e-9),np.mean(d>0),np.mean(d<0)])
    pd.DataFrame(rows,columns=['language','feature','human_mean','generated_mean','paired_difference','standardized_difference','fraction_higher','fraction_lower']).to_csv('feature_evidence.csv',index=False)
    pd.DataFrame(desc,columns=['language','partition','sources','router_errors','median_H_length','median_G_length']).to_csv('audit.csv',index=False)
