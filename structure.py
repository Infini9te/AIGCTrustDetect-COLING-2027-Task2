from models import *
from sklearn.preprocessing import normalize
def maps(s):
    d=u.normalize('NFD',s)
    # Remove lexical identity while preserving case, marks, punctuation and word boundaries.
    shape=''.join('A' if ch.isupper() else 'a' if ch.isalpha() else '0' if ch.isdigit() else ch for ch in d)
    bare=''.join(ch for ch in d if u.category(ch)!='Mn')
    # context of starts, breaks, ends
    edges='|'.join(p[:9]+'#'+p[-9:] for p in re.split(r'[\n.?!。？！؛،,，;:：]+',s) if p)
    return shape,bare,edges
def inputs(texts):
    views=list(zip(*map(maps,texts)))
    return [HashingVectorizer(analyzer='char',ngram_range=n,n_features=2**18,lowercase=False,alternate_sign=False,norm=None,dtype=np.float32).transform(t) for n,t in zip([(2,7),(1,4),(2,4)],views)]
def fit_one(x,y):
    tf=TfidfTransformer(sublinear_tf=True).fit(x);a=tf.transform(x)
    m=SGDClassifier(loss='hinge',alpha=1e-5,tol=None,max_iter=35,random_state=17,average=True,class_weight='balanced').fit(a,y)
    return tf,m
def apply_one(model,x):
    tf,m=model
    return expit(2*m.decision_function(tf.transform(x)))
def run_extra(lang,stage):
    fold=np.load(lang+'.fold.npy').repeat(6); y=(np.arange(len(fold))%6!=0).astype(int)
    xx=inputs([t for r in data() if r[0]==lang for t in r[1:]])
    if stage=='fit':
        joblib.dump([fit_one(x,y) for x in xx],lang+'.structure.joblib',compress=3);return
    pred=np.full((len(y),3),np.nan)
    for k in (range(4) if stage=='dev' else [4]):
        tr=(fold!=k)&(fold<4);te=fold==k
        for j,x in enumerate(xx):pred[te,j]=apply_one(fit_one(x[tr],y[tr]),x[te])
        print(lang,k,[round(f1_score(y[te],p>=.5,average='macro',sample_weight=np.where(y[te],1,5)),5) for p in pred[te].T],flush=True)
    np.save(lang+'.structure.'+stage+'.npy',pred)
if __name__=='__main__':
    for lang in LANG: run_extra(lang,sys.argv[1])
