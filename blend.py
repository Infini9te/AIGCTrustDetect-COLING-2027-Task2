from models import *
from scipy.special import logit,logsumexp
from scipy.optimize import minimize
VIEWS=['raw','clean','style','risk','structure']
NAMES=['raw SVM','raw ranking','raw odds','clean SVM','clean ranking','clean odds','style linear','extra trees','boosting','point loss','mean pair','hard pair','shape','unmarked','edges']
def get(lang,stage):
    fold=np.load(lang+'.fold.npy')
    a=np.column_stack([np.load(lang+'.'+v+'.'+stage+'.npy') for v in VIEWS]).reshape(-1,6,15)
    keep=fold<4 if stage=='dev' else fold==4
    assert np.isfinite(a[keep]).all()
    return a[keep],fold[keep]
def transform(a):return np.clip(logit(np.clip(a,1e-6,1-1e-6)),-5,5)
def score(z,ratio=1):
    f=z[:,0].mean(axis=0);t=z[:,1:].mean(axis=1).mean(axis=0)
    return ratio*t/(ratio*(1+t)+f)+(1-f)/(2-f+ratio*(1-t))
def learn(a,fold,kind):
    x=transform(a);n=x.shape[-1]
    blocks=[fold==j for j in np.unique(fold)]
    def loss(v):
        s=x@v[:-1]+v[-1]
        z=expit(2*s)
        cost=np.logaddexp(0,s[:,0])+np.logaddexp(0,-s[:,1:]).mean(1)
        if kind=='tail':
            cost+=.15*np.logaddexp(0,-s[:,1:].min(1))
        risks=[]
        for mask in blocks:
            b=z[mask]
            risks.append(cost[mask].mean()+(1-score(b))+.3*(1-score(b,5)))
        risks=np.array(risks)
        obj=risks.mean()
        if kind=='tail':obj=.5*obj+.5*.05*logsumexp(risks/.05)
        return obj+.024*np.sum(v[:-1]**2)+.009*v[-1]**2
    r=minimize(loss,np.r_[np.ones(n)/n,0],method='SLSQP',bounds=[(0,1)]*n+[(-1.,1.)],constraints={'type':'eq','fun':lambda v:v[:-1].sum()-1},options={'maxiter':100,'ftol':1e-8})
    assert r.success,r.message
    return r.x
def apply(a,v):return expit(transform(a)@np.array(v[:-1])+v[-1])
def design():
    cfg={};rows=[]
    for lang in LANG:
        a,fold=get(lang,'dev')
        vlist={}
        for mode in ['mean','tail']:
            v=learn(a,fold,mode);vlist[mode]=v.tolist()
        cfg[lang]=vlist
        p=np.dstack([a,a.mean(2),*[apply(a,v) for v in vlist.values()]])
        for name,b in zip(NAMES+['equal','mean blend','tail blend'],p.transpose(2,0,1)):
            rows.append([lang,name,score(b>=.5),score(b>=.5,5),min(score(b[fold==i]>=.5) for i in range(4))])
        print(lang,rows[-3:],flush=True)
    import pandas as pd
    pd.DataFrame(rows,columns=['language','method','balanced','unique','worst_block']).to_csv('development.csv',index=False)
    Path('weights.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':design()
