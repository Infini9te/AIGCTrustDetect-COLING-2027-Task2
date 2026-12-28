import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='2'
import json,zlib,hashlib,re,unicodedata as u,collections as c
from pathlib import Path
import numpy as np
def data():
    b=Path('2_train.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()=='260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840'
    d=json.loads(b)
    assert len(d)==len(set(x['id'] for x in d))==20000 and all(x['split']=='train' for x in d)
    groups={}
    for x in d:
        h=x['HWT']
        groups.setdefault(h,[x['language'],h]).append(x['LGT'])
        assert groups[h][0]==x['language']
    assert len(groups)==4000 and all(len(g)==7 for g in groups.values())
    assert len(set(t for g in groups.values() for t in g[1:]))==24000
    return list(groups.values())
def clean(s):
    return ' '.join(''.join(ch for ch in u.normalize('NFC',s.lower()) if ch.isalpha() or ch.isspace()).split())
def style(s):
    n=max(1,len(s)); f={'length':len(s)}
    chars=c.Counter(s)
    cat=c.Counter()
    for ch,count in chars.items(): cat[u.category(ch)]+=count
    for k in 'Lu Ll Lo Mn Mc Nd Po Pd Ps Pe Pi Pf Sm Zs Cc Cf'.split(): f[k]=cat[k]/n
    for ch in " \n\t.,:;!?،؛؟。！？、，「」：“”《》·'\"()-[]…": f['U%04X'%ord(ch)]=chars[ch]/n
    for key,seq in [('start',s[:1]),('end',s[-1:])]:
        for p in 'PLZMN': f[key+p]=int(bool(seq) and u.category(seq)[0]==p)
        f[key+'upper']=int(seq.isupper())
    f['double_space']=s.count('  ')/n
    f['nfc']=int(s!=u.normalize('NFC',s))
    f['compressed']=len(zlib.compress(s.encode(),3))/max(1,len(s.encode()))
    for k,parts in [('word',s.split()),('line',s.splitlines()),('phrase',re.split(r'[,.:;!?،؛؟。！？、，：；·\n]+',s))]:
        a=np.array([len(x) for x in parts if x] or [0])
        f[k+'Mean']=a.mean();f[k+'SD']=a.std();f[k+'Max']=a.max()
        f[k+'CV']=a.std()/(a.mean()+.01);f[k+'Unique']=len(set(parts))/max(1,len(parts))
    for k in (1,2,3,5,9):
        freq=chars if k==1 else c.Counter(s[i:i+k] for i in range(len(s)-k+1))
        a=np.fromiter(freq.values(),float) if freq else np.ones(1)
        p=a/a.sum()
        f['unique%d'%k]=len(p)/n;f['entropy%d'%k]=-p@np.log(p)
        f['top%d'%k]=p.max();f['single%d'%k]=(a==1).mean()
        f['collision%d'%k]=p@p
    for k in (1,2,4,8):
        f['lag%d'%k]=sum(a==b for a,b in zip(s,s[k:]))/n
    return f
def both(t): return list(style(t).values())+list(style(clean(t)).values())
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    g=data()
    with ProcessPoolExecutor(5) as pool:
        for lang in sorted(set(x[0] for x in g)):
            texts=[t for row in g if row[0]==lang for t in row[1:]]
            x=np.array(list(pool.map(both,texts,chunksize=40)))
            np.save(lang+'.npy',x);print(lang,x.shape,flush=True)
