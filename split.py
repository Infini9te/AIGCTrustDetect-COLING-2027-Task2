from features import *
def folds(rows):
    # Link sources sharing several long text fragments, including their variants.
    owners={};links=c.Counter();parent=list(range(len(rows)))
    def root(i):
        while i!=parent[i]: i=parent[i]
        return i
    for i,r in enumerate(rows):
        for t in r[1:]:
            s=clean(t)
            for h in set(hashlib.blake2b(s[j:j+40].encode(),digest_size=10).digest() for j in range(0,len(s)-39,5)):
                a=owners.setdefault(h,i)
                if a!=i: links[a,i]+=1
    for (a,b),v in links.items():
        if v>=5: parent[root(b)]=root(a)
    return np.array([root(i)//200 for i in range(len(rows))])
if __name__=='__main__':
    g=data()
    for lang in sorted(set(r[0] for r in g)):
        a=folds([r for r in g if r[0]==lang]);np.save(lang+'.fold.npy',a);print(lang,np.bincount(a))
