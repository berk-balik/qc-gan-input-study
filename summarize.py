"""Check matched utterances, report means, paired differences and an audio example."""
import argparse
from pathlib import Path
import csv
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft

labels={'noisy':'Gürültülü','time':'Özgün zaman farkı','zero':'Sıfır kanal','freq':'Frekans farkı'}
def write(path, rows):
    with path.open('w',newline='',encoding='utf-8') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def summarize(folder, expected):
    rows=[]
    for path in sorted(folder.glob('part*.csv')):
        with path.open() as file:
            rows.extend(csv.DictReader(file))
    if len(rows)!=expected or len({r['id'] for r in rows})!=expected:
        raise ValueError(f'{len(rows)} satır var. Beklenen benzersiz kayıt sayısı {expected}.')
    rows.sort(key=lambda x:x['id'])
    write(folder/'scores.csv',rows)
    means=[]
    diffs=[]
    for group in ['all']+sorted({r['speaker'] for r in rows}):
        subset=[r for r in rows if group=='all' or r['speaker']==group]
        for mode in labels:
            item=dict(speaker=group,mode=mode,n=len(subset))
            for metric in ['pesq','stoi']:
                values=np.array([float(row[mode+'_'+metric]) for row in subset])
                assert np.isfinite(values).all()
                item[metric]=values.mean()
                if mode!='time':
                    delta=np.array([float(row['time_'+metric]) for row in subset])-values
                    diffs.append(dict(speaker=group,contrast='time-'+mode,metric=metric,
                                      mean=delta.mean(),median=np.median(delta),
                                      wins=int(sum(delta>0)),ties=int(sum(delta==0)),n=len(delta)))
            means.append(item)
            if group=='all':
                print(f"{labels[mode]:22} {len(subset)}   PESQ {item['pesq']:.4f}   STOI {item['stoi']:.4f}")
    write(folder/'means.csv',means)
    write(folder/'paired.csv',diffs)

def plot(folder):
    file=sorted(folder.glob('*_clean.wav'))[0]
    name=file.stem.split('_clean')[0]
    fig,axes=plt.subplots(5,1,figsize=(10,9),sharex=True,sharey=True,layout='constrained')
    for ax,(mode,title) in zip(axes,{'clean':'Temiz referans',**labels}.items()):
        x,sr=sf.read(folder/f'{name}_{mode}.wav')
        f,t,z=stft(x,sr,nperseg=400,noverlap=300)
        im=ax.pcolormesh(t,f/1000,20*np.log10(np.maximum(abs(z),1e-8)),
                         shading='auto',vmin=-90,vmax=-20,cmap='magma')
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel('kHz')
    axes[-1].set_xlabel('Zaman (s)')
    fig.colorbar(im,ax=axes,label='Genlik (dB, referans 1)')
    fig.suptitle(f'VoiceBank+DEMAND  •  {name}  •  QC-GAN Tiny')
    fig.savefig(folder/'spectrogram.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--expected',type=int,default=824)
    args=parser.parse_args()
    summarize(args.out,args.expected)
    plot(args.out)
