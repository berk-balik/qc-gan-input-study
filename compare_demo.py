"""Compare the six generator outputs on a bundled 16 kHz recording."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import soundfile as sf
from model import load_model, enhance, torch
from pesq import pesq
from pystoi import stoi
from matplotlib import pyplot as plt
from scipy.signal import stft

def metrics(x,y):
    a=x.astype(float); a-=a.mean()
    b=y.astype(float); b-=b.mean()
    p=a*((a@b)/(a@a))
    return [pesq(16000,x,y,'wb'),stoi(x,y,16000),10*np.log10((p@p)/((b-p)@(b-p)))]

def compare(key='p257_191',repo='QC-GAN',folder='demo_out'):
    torch.set_num_threads(3)
    out=Path(folder); out.mkdir(exist_ok=True,parents=True)
    def read(name):
        x,sr=sf.read(f'results/{key}_{name}.wav',dtype='float32')
        assert sr==16000 and x.ndim==1
        return x
    x,y=read('clean'),read('noisy')
    net=load_model(repo,'cuda' if torch.cuda.is_available() else 'cpu')
    modes=['time','zero','freq']
    waves={'clean':x,'noisy':y}
    for m in modes: waves[m+'_before']=enhance(net,y,m)
    hashes=json.loads(Path('fine_tuning/checksums.json').read_text())
    for m in modes:
        p=Path('fine_tuning/weights')/(m+'_best.pt')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[m]
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        waves[m+'_after']=enhance(net,y,m)
    rows=[]
    fig,axes=plt.subplots(4,2,figsize=(11,8),layout='constrained',sharex=True,sharey=True)
    names=['clean','noisy']+[m+'_'+t for m in modes for t in ['before','after']]
    titles=['Temiz referans','Gürültülü giriş']+[m+' • '+t for m in ['Time','Zero','Freq'] for t in ['Önce','Sonra']]
    for ax,n,label in zip(axes.flat,names,titles):
        v=waves[n]
        sf.write(out/(n+'.wav'),v,16000,subtype='PCM_16')
        if n!='clean': rows.append([n,*metrics(x,v)])
        f,t,s=stft(v,16000,nperseg=400,noverlap=300)
        im=ax.imshow(20*np.log10(abs(s)+1e-9),extent=[0,t[-1],0,8],origin='lower',aspect='auto',vmin=-90,vmax=-30,cmap='magma')
        ax.set_title(label,loc='left')
    fig.supxlabel('Zaman (s)');fig.supylabel('Frekans (kHz)')
    fig.colorbar(im,ax=axes,label='Genlik (dB)')
    fig.savefig(out/'spectra.png',dpi=140);plt.close(fig)
    with open(out/'scores.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['signal','PESQ','STOI','SI-SDR']);w.writerows(rows)
    for r in rows: print('%-14s %.5f %.5f %.3f'%tuple(r))
    return rows
if __name__=='__main__': compare()
