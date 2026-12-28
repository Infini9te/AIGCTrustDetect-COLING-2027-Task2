from select_model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cfg=json.loads(Path('weights.json').read_text());sel=json.loads(Path('selection.json').read_text())
rng=np.random.default_rng(2027);out=[];allpred=[];checks=[]
for lang in LANG:
    a,f=get(lang,'hold')
    p=candidates(a,cfg[lang])
    name,th=sel[lang]
    z=p[:,:,LABELS.index(name)]
    b=np.dstack([p>=.5,z>=th])
    allpred.append(b)
    lengths=np.load(lang+'.npy')[:,0].reshape(-1,6)[np.load(lang+'.fold.npy')==4]
    for i in range(1,6):
        checks.append([lang,'variant occurrence '+str(i),score(b[:,[0,i],-1])])
    closest=np.abs(lengths[:,1:]-lengths[:,0,None]).argmin(1)+1
    checks.append([lang,'closest length',score(np.column_stack([b[:,0,-1],b[np.arange(len(b)),closest,-1]]))])
    np.save(lang+'.decisions.npy',b)
for lang,b in zip(LANG+['Pooled'],allpred+[np.concatenate(allpred)]):
    for j,label in enumerate(LABELS+['selected']):
        q=b[:,:,j];fp=q[:,0].sum();fn=(~q[:,1:]).sum()
        truth=np.tile([0,1,1,1,1,1],len(q))
        assert abs(f1_score(truth,q.ravel(),average='macro')-score(q,5))<1e-9
        out.append([lang,label,len(q),score(q,5),score(q),fp,fn,np.mean((~q[:,0])&q[:,1:].all(1))])
df=pd.DataFrame(out,columns=['language','method','sources','unique_F1','balanced_F1','false_AI','missed_AI','all_six_correct'])
df.to_csv('holdout.csv',index=False)
pd.DataFrame(checks,columns=['language','stress','F1']).to_csv('stress.csv',index=False)
print(df[df.method=='selected'].to_string(index=False));print(df[df.language=='Pooled'].round(5).to_string(index=False))
boot=[]
for i in range(2000):
    q=np.concatenate([p[rng.integers(len(p),size=len(p))][:,:,[0,-1]] for p in allpred])
    a,b=score(q,5);c,d=score(q)
    boot.append([b,b-a,d,d-c])
ci=pd.DataFrame(np.percentile(boot,[2.5,97.5],axis=0),columns=['unique','delta_vs_raw','balanced','balanced_delta_vs_raw'],index=['low','high'])
ci.to_csv('intervals.csv');print(ci)
fig,axs=plt.subplots(1,2,figsize=(12,5.6),layout='constrained')
for ax,metric,title in zip(axs,['unique_F1','balanced_F1'],['One human to five generations','Equal weight for each class']):
    y=np.arange(5)
    for j,(method,color) in enumerate([('raw SVM','#987045'),('mean pair','#657897'),('selected','#007668')]):
        v=df[df.method==method][metric].values*100
        ax.scatter(v,y+.19*(j-1),s=55,color=color,label=method)
        if j==2:
            for k,t in enumerate(v):ax.text(t+.42,k+.19,f'{t:.2f}',va='center',fontsize=9)
    ax.set_yticks(y,LANG+['Pooled']);ax.set_xlim(right=103.5);ax.set_xlabel('Macro-F1 (%)');ax.set_title(title);ax.grid(axis='x',alpha=.22);ax.spines[['top','right']].set_visible(False)
axs[0].legend(loc='lower left',bbox_to_anchor=(0,-.32),ncol=3,frameon=False)
fig.suptitle('Task 2   /   Internal holdout · 757 source families',fontsize=16)
fig.savefig('Holdout.png',dpi=180,bbox_inches='tight')
fig,ax=plt.subplots(figsize=(11,4.6),layout='constrained')
m=pd.read_csv('development.csv').pivot(index='language',columns='method',values='balanced').loc[LANG,NAMES]
im=ax.imshow(m.values,vmin=.65,vmax=1,cmap='viridis',aspect='auto')
for i,row in enumerate(m.values):
    for j,val in enumerate(row):ax.text(j,i,f'{100*val:.1f}',ha='center',va='center',fontsize=8,color='white' if val<.86 else 'black')
ax.set_xticks(range(15),NAMES,rotation=40,ha='right');ax.set_yticks(range(4),LANG);ax.set_title('Four development folds   /   Class-balanced Macro-F1 (%)',pad=15)
fig.savefig('Development.png',dpi=175,bbox_inches='tight')

