from features import *
import joblib,sys
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import SGDClassifier,LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from scipy.special import expit
LANG=['Ancient Greek','Arabic','Classical Chinese','Latin']
def vector(texts,view):
    return HashingVectorizer(analyzer='char',ngram_range=(1,4),n_features=2**18,lowercase=False,alternate_sign=False,norm=None,dtype=np.float32).transform(texts if view=='raw' else map(clean,texts))
def train(x,y,view):
    w=np.where(y==0,3.,.6)
    if view=='style':
        scaler=StandardScaler().fit(x)
        return (scaler,LogisticRegression(C=.08,max_iter=800).fit(scaler.transform(x),y,sample_weight=w),
            ExtraTreesClassifier(n_estimators=200,min_samples_leaf=1,max_features=.3,n_jobs=3,random_state=32,class_weight='balanced').fit(x,y),
            HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=12,l2_regularization=1,early_stopping=False,random_state=1).fit(x,y,sample_weight=w))
    tf=TfidfTransformer(sublinear_tf=True).fit(x)
    a=tf.transform(x)
    def clf(loss,seed):
        return SGDClassifier(loss=loss,alpha=2e-5,tol=None,max_iter=22,random_state=seed,average=True,fit_intercept=False)
    svc=clf('hinge',18).fit(a,y,sample_weight=w.astype('f'))
    diff=a[y==1]-a[np.repeat(np.flatnonzero(y==0),5)]
    signs=np.random.default_rng(54).choice([-1,1],size=diff.shape[0]).astype('f')
    rank=clf('log_loss',31).fit(diff.multiply(signs[:,None]).tocsr(),(signs>0).astype(int))
    ratio=np.log((1+np.asarray((x[y==1]>0).sum(0)).ravel())/(1+(y==1).sum()))-np.log((1+np.asarray((x[y==0]>0).sum(0)).ravel())/(1+(y==0).sum()))
    coef=np.stack([svc.coef_[0],rank.coef_[0],ratio],1).astype('f')
    scores=a@coef
    means=np.array([scores[y==j].mean(0) for j in [0,1]])
    return tf,coef,means.mean(0),np.maximum(means[1]-means[0],.001)
def predict_view(model,x,view):
    if view=='style':
        sc,lr,et,hg=model
        return np.column_stack([lr.predict_proba(sc.transform(x))[:,1],et.predict_proba(x)[:,1],hg.predict_proba(x)[:,1]])
    tf,coef,mid,scale=model
    return expit(8*(tf.transform(x)@coef-mid)/scale)
def run(lang,view,stage):
    fold=np.load(lang+'.fold.npy').repeat(6)
    y=(np.arange(len(fold))%6!=0).astype(int)
    if view=='style': x=np.load(lang+'.npy')
    else: x=vector([t for r in data() if r[0]==lang for t in r[1:]],view)
    path=lang+'.'+view
    if stage=='fit':
        joblib.dump(train(x,y,view),path+'.joblib',compress=3);return
    out=np.full((len(y),3),np.nan)
    for k in (range(4) if stage=='dev' else [4]):
        tr=(fold!=k)&(fold<4);te=fold==k
        m=train(x[tr],y[tr],view);out[te]=predict_view(m,x[te],view)
        print(lang,view,k,[round(f1_score(y[te],p>=.5,average='macro',sample_weight=np.where(y[te],1,5)),4) for p in out[te].T],flush=True)
    np.save(path+'.'+stage+'.npy',out)
if __name__=='__main__':
    for v in sys.argv[2:]:
        for lang in LANG: run(lang,v,sys.argv[1])
