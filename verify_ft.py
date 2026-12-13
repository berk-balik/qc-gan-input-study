"""Check both experiments and reproduce the nine paired tests from the report."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
R=Path('fine_tuning/results')
def read(p):
    with open(p,encoding='utf8') as f: return list(csv.DictReader(f))
def index(rows,*keys):
    d={tuple(row[k] for k in keys):row for row in rows}
    assert len(d)==len(rows)
    return d
s=json.loads((R/'split.json').read_text())
a,b,c=[set(s[k]) for k in ('train','val','test')]
assert (len(a),len(b),len(c),len(a|b|c))==(1000,100,824,1924)
assert len({k.split('_')[0] for k in a}&{k.split('_')[0] for k in b})==0
old=index(read('results/all_scores.csv'),'id')
new=index(read(R/'test.csv'),'id','mode')
pairs=index(read(R/'kayit_bazinda.csv'),'id','giris','olcut')
assert (len(old),len(new),len(pairs))==(824,2472,7416)
summary=index(read(R/'karsilastirma.csv'),'giris','olcut')
hashes=json.loads(Path('fine_tuning/checksums.json').read_text())
tests=[]
for m in ['time','zero','freq']:
    digest=hashlib.sha256(Path('fine_tuning/weights',m+'_best.pt').read_bytes()).hexdigest()
    assert digest==hashes[m]
    h=read(R/(m+'.csv'))
    assert len(h)==5
    best=min(h,key=lambda x:float(x['val_loss']))['epoch']
    sub=index(read(R/(m+'_test.csv')),'id')
    for x in ['pesq','stoi','sisdr']:
        d=[]
        for k in sorted(c):
            r=pairs[k,m,x]
            assert new[k,m]==sub[k,] and new[k,m]['model_hash']==digest
            u=float(old[k,][m+'_'+x]);v=float(new[k,m][x])
            assert max(abs(float(r[label])-n) for label,n in zip(['once','sonra','fark'],[u,v,v-u]))<1e-8
            d.append(v-u)
        d=np.array(d); pos=int(sum(d>0));neg=int(sum(d<0))
        row=summary[m,x]
        assert best==row['secilen_epoch'] and pos==int(row['artan']) and abs(d.mean()-float(row['fark']))<1e-8
        tests.append((binomtest(pos,pos+neg).pvalue,m,x,pos,neg,d.mean()))
p_adj=0
for i,(p,m,x,pos,neg,diff) in enumerate(sorted(tests)):
    p_adj=max(p_adj,min(1,p*(9-i)))
    print(m,x,'wins',pos,'losses',neg,'mean',round(diff,6),'Holm',p_adj)
