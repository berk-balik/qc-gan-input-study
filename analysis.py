"""Join official labels by utterance ID, calculate paired statistics and figures."""
import argparse,csv,hashlib,zipfile
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODES=['noisy','time','zero','freq']
METRICS=['pesq','stoi','sisdr']
NAMES=['Gürültülü','Zaman farkı','Sıfır kanal','Frekans farkı']
URL='https://datashare.ed.ac.uk/bitstreams/11185dc8-9cf1-405b-b858-35bd6a04aedd/download'

# C. Valentini-Botinhao, Edinburgh DataShare, doi:10.7488/ds/2117
# Unchanged log_testset.txt, compressed to avoid a network dependency.
import zlib,base64
def labels():
    raw=zlib.decompress(base64.b64decode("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"))
    if hashlib.sha256(raw).hexdigest()!="6cb8dc69aac3473bbe8709357411fc9a63c8c1d273938893129300df647d67c0":
        raise ValueError("Test etiketleri doğrulanamadı.")
    lines=raw.decode().splitlines()
    data={key:(noise,float(snr)) for key,noise,snr in map(str.split,lines)}
    assert len(data)==len(lines)==824
    return data

def read(paths):
    records={}
    for path in paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                name=row['id']
                if name in records: raise ValueError('Tekrarlı kayıt '+name)
                records[name]={k:(v if k in ('id','speaker','noise') else float(v)) for k,v in row.items()}
    return records

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def paired(rows):
    tests=[]
    for m in ['zero','freq']:
        for metric in METRICS:
            d=np.array([r['time_'+metric]-r[m+'_'+metric] for r in rows])
            wins=int(sum(d>0))
            n=int(sum(d!=0))
            p=binomtest(wins,n,.5).pvalue if n else 1.
            tests.append(dict(contrast='time-'+m,metric=metric,mean=d.mean(),
                              median=np.median(d),wins=wins,losses=n-wins,ties=len(d)-n,p=p))
    prev=0
    for i,t in enumerate(sorted(tests,key=lambda t:t['p'])):
        prev=min(1,max(prev,(len(tests)-i)*t['p']))
        t['holm_p']=prev
    return tests

def aggregate(rows):
    groups=[]
    for field in ('all','snr_db','noise','speaker'):
        for value in (['all'] if field=='all' else sorted({x[field] for x in rows})):
            subset=[x for x in rows if field=='all' or x[field]==value]
            for mode in MODES:
                item=dict(group=field,value=value,mode=mode,n=len(subset))
                for metric in METRICS:
                    item[metric]=np.mean([x[mode+'_'+metric] for x in subset])
                groups.append(item)
    return groups

def plot(groups,out):
    fig,axs=plt.subplots(1,3,figsize=(10,3.2),layout='constrained')
    for j,(ax,metric,title) in enumerate(zip(axs,METRICS,['PESQ-WB','STOI','SI-SDR (dB)'])):
        for mode,name,color,marker in zip(MODES,NAMES,['#687485','#00549F','#C05B00','#218354'],'os^D'):
            sub=[g for g in groups if g['group']=='snr_db' and g['mode']==mode]
            ax.plot([g['value'] for g in sub],[g[metric] for g in sub],marker=marker,
                    lw=1.6,label=name,color=color,markersize=5)
        ax.set_title(title)
        ax.set_xticks([2.5,7.5,12.5,17.5])
        ax.set_xlabel('Giriş SNR (dB)')
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(out/'snr.pdf',bbox_inches='tight')
    fig.savefig(out/'snr.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--expected',type=int,default=824)
    a=p.parse_args()
    out=a.out
    base=read([out/'scores.csv']) if (out/'scores.csv').is_file() else read(out.glob('part*.csv'))
    extra=read(out.glob('extra*.csv'))
    tags=labels()
    if base.keys()!=extra.keys() or len(base)!=a.expected or not base.keys()<=tags.keys():
        raise ValueError(f"Beklenen {a.expected}, ana ölçüm {len(base)}, ek ölçüm {len(extra)}. Ana ölçümde eksik: {sorted(extra.keys()-base.keys())[:5]}, ek ölçümde eksik: {sorted(base.keys()-extra.keys())[:5]}, etiketsiz: {sorted(base.keys()-tags.keys())[:5]}")
    rows=[]
    for key in sorted(base):
        r={**base[key],**extra[key]}
        r['noise'],r['snr_db']=tags[key]
        r['waveform_snr_db']=r.pop('snr')
        for m in MODES[1:]:
            r[m+'_rtf']=r[m+'_seconds']/r['seconds']
        assert all(np.isfinite(v) for v in r.values() if isinstance(v,float))
        rows.append(r)
    write(out/'all_scores.csv',rows)
    gains=[]
    for snr in sorted(set(x['snr_db'] for x in rows)):
        subset=[x for x in rows if x['snr_db']==snr]
        delta=np.array([[x['time_'+m]-x['noisy_'+m] for m in METRICS] for x in subset])
        gains.append(dict(snr_db=snr,n=len(subset),delta_pesq=delta[:,0].mean(),
                          delta_stoi=delta[:,1].mean(),delta_sisdr=delta[:,2].mean(),
                          pesq_up_sisdr_down=int(sum((delta[:,0]>0)&(delta[:,2]<0)))))
    write(out/'gains.csv',gains)
    groups=aggregate(rows)
    write(out/'groups.csv',groups)
    write(out/'tests.csv',paired(rows))
    duration=sum(x['seconds'] for x in rows)
    rt=[]
    for m in MODES[1:]:
        values=[x[m+'_rtf'] for x in rows]
        rt.append(dict(mode=m,n=len(rows),audio_seconds=duration,
                       total_rtf=sum(x[m+'_seconds'] for x in rows)/duration,
                       median=np.median(values),p95=np.quantile(values,.95)))
    write(out/'rtf.csv',rt)
    print((out/'tests.csv').read_text(),(out/'rtf.csv').read_text())
    plot(groups,out)
if __name__=='__main__': main()
