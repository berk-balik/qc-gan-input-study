"""Paired SI-SDR, measured SNR and synchronized inference timing."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse,csv,time,platform,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from evaluate import read_audio, MODES
from model import load_model,enhance,torch

def ratio(a,b):
    return 10*np.log10(np.sum(a*a)/np.sum(b*b))

def sisdr(ref,y):
    x=ref.astype('float64')-np.mean(ref,dtype='float64')
    y=y.astype('float64')-np.mean(y,dtype='float64')
    target=x*((x@y)/(x@x))
    return ratio(target,y-target)

def main():
    p=argparse.ArgumentParser()
    for k,v in dict(repo='QC-GAN',data='test.parquet',out='results').items():
        p.add_argument('--'+k,default=v)
    for k,v in dict(part=0,parts=1,limit=824).items():
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    out=Path(a.out)
    out.mkdir(exist_ok=True,parents=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    net=load_model(a.repo,device)
    table=pq.read_table(a.data)
    order=np.random.default_rng(2026).permutation(824)[:a.limit]
    path=out/f'extra{a.part}.csv'
    done=set()
    if path.exists():
        with path.open() as f: done={r['id'] for r in csv.DictReader(f)}
    def sync():
        if device=='cuda': torch.cuda.synchronize()
    enhance(net,np.random.default_rng(1).normal(size=16000).astype('float32'),'time')
    sync()
    info=dict(torch=torch.__version__,device=device,threads=torch.get_num_threads(),parts=a.parts,
              processor=torch.cuda.get_device_name() if device=='cuda' else platform.processor())
    if device=='cpu' and Path('/proc/cpuinfo').exists():
        info['processor']=next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l),info['processor'])
    (out/f'environment{a.part}.json').write_text(json.dumps(info,indent=2))
    with path.open('a',newline='') as f:
        writer=None
        for k,i in enumerate(order[a.part::a.parts]):
            row=table.slice(int(i),1).to_pylist()[0]
            if row['id'] in done: continue
            x,y=map(read_audio,(row['clean'],row['noisy']))
            assert x.shape==y.shape
            r=dict(id=row['id'],seconds=len(x)/16000,snr=ratio(x.astype(float),y.astype(float)-x),
                   noisy_sisdr=sisdr(x,y))
            modes=MODES[1:]
            j=(k+a.part)%3
            for m in modes[j:]+modes[:j]:
                sync()
                t=time.perf_counter()
                pred=enhance(net,y,m)
                sync()
                r[m+'_seconds']=time.perf_counter()-t
                r[m+'_sisdr']=sisdr(x,pred)
            assert np.isfinite(list(r.values())[1:]).all()
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=sorted(r))
                if not done: writer.writeheader()
            writer.writerow(r)
            f.flush()
            if k%20==0: print(k,flush=True)
if __name__=='__main__': main()
