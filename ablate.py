from select_model import *
# Post-freeze diagnostics, not used to choose official model.
rows=[]
for lang in LANG:
    d,f=get(lang,'dev');h,_=get(lang,'hold')
    for name,drop in [('all',[]),('no custom pair',[10,11]),('no rank',[1,4,10,11]),('no style',[6,7,8]),('no structure',[12,13,14]),('no unmarked',[13]),('no raw',[0,1,2])]:
        use=[j for j in range(15) if j not in drop]
        v=learn(d[:,:,use],f,'tail')
        s=apply(h[:,:,use],v)
        rows.append([lang,name,score(s>=.5,5),score(s>=.5)])
pd.DataFrame(rows,columns=['language','tail_refit','unique_F1','balanced_F1']).to_csv('ablation.csv',index=False)
print(pd.read_csv('ablation.csv').pivot(index='tail_refit',columns='language',values='unique_F1').round(5))
