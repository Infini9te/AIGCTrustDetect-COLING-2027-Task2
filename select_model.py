from blend import *
import pandas as pd
def candidates(a,v):
    b=apply(a,v['mean']);t=apply(a,v['tail'])
    return np.dstack([a,a.mean(2),b,t,(t+b)/2,(a.mean(2)+b+t)/3])
LABELS=NAMES+['equal','mean blend','tail blend','dual','shrink']
if __name__=='__main__':
    cfg=json.loads(Path('weights.json').read_text())
    choices={};rows=[]
    for lang in LANG:
        a,f=get(lang,'dev');p=candidates(a,cfg[lang])
        best=-10
        for j in range(15,len(LABELS)):
            for th in np.arange(.35,.661,.01):
                b=p[:,:,j]>=th
                v=np.array([score(b[f==k],r) for k in range(4) for r in (1,5)])
                obj=.7*v.mean()+.3*v.min()-.10*(th-.5)**2
                rows.append([lang,LABELS[j],th,v.mean(),v.min(),obj])
                if obj>best:best=obj;choices[lang]=[LABELS[j],round(float(th),2)]
    print(choices)
    Path('selection.json').write_text(json.dumps(choices,indent=2))
    pd.DataFrame(rows,columns=['language','method','threshold','mean_F1','worst_F1','objective']).to_csv('thresholds.csv',index=False)
