from models import *
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
def encode(texts):
    # Boundary sentinels let suffixes and openings contribute without accessing neighbours.
    return HashingVectorizer(analyzer='char',ngram_range=(2,5),n_features=2**18,lowercase=False,alternate_sign=False,norm=None,dtype=np.float32).transform('\x02'+s+'\x03' for s in texts)
def objective(v,x,alpha,tau):
    # Rows are ordered (human, five rewrites). The standalone classifier is class-balanced.
    w=v[:-1]; z=(x@w.astype('f')).astype(float).reshape(-1,6)+v[-1]
    p=z[:,1:]; h=z[:,0]
    loss=np.logaddexp(0,h).sum()+np.logaddexp(0,-p).sum()/5
    grad=np.empty_like(z);grad[:,0]=expit(h);grad[:,1:]=-expit(-p)/5
    if alpha:
        d=h[:,None]-p+1
        l=np.logaddexp(0,d)
        if tau:
            q=softmax(l/tau,axis=1)
            loss+=alpha*tau*(logsumexp(l/tau,axis=1)-np.log(5)).sum()
        else:
            q=.2
            loss+=alpha*l.sum()/5
        a=alpha*q*expit(d)
        grad[:,0]+=a.sum(1);grad[:,1:]-=a
    reg=.012
    return loss+.5*reg*(w@w),np.r_[x.T@grad.ravel().astype('f')+reg*w,grad.sum()]
def fit(x,all_variants=True):
    tf=TfidfTransformer(sublinear_tf=True).fit(x)
    a=tf.transform(x)
    params=[(0,0),(1,0),(1,.18)] if all_variants else [(1,.18)]
    co=[]
    for alpha,tau in params:
        res=minimize(objective,np.zeros(a.shape[1]+1),args=(a,alpha,tau),jac=True,method='L-BFGS-B',options={'maxiter':38,'maxcor':4})
        co.append(res.x.astype('f'))
    return tf,np.stack(co,1)
def evaluate(model,x):
    tf,coef=model
    return expit(tf.transform(x)@coef[:-1]+coef[-1])
def run_custom(lang,stage):
    fold=np.load(lang+'.fold.npy').repeat(6)
    x=encode([t for r in data() if r[0]==lang for t in r[1:]])
    y=np.arange(len(fold))%6!=0
    if stage=='fit':
        joblib.dump(fit(x),lang+'.risk.joblib',compress=3);return
    pred=np.full((len(y),3),np.nan)
    for k in (range(4) if stage=='dev' else [4]):
        tr=(fold!=k)&(fold<4);te=fold==k
        pred[te]=evaluate(fit(x[tr]),x[te])
        print(lang,k,[round(f1_score(y[te],p>=.5,average='macro',sample_weight=np.where(y[te],1,5)),5) for p in pred[te].T],flush=True)
    np.save(lang+'.risk.'+stage+'.npy',pred)
if __name__=='__main__':
    for lang in LANG: run_custom(lang,sys.argv[1])
