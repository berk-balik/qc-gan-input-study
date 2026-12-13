"""Paired evaluation. Each row corresponds to one original utterance."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, csv, io, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from pesq import pesq
from pystoi import stoi
from model import load_model, enhance, torch

MODES = ['noisy','time','zero','freq']

def read_audio(item):
    x,sr=sf.read(io.BytesIO(item['bytes']),dtype='float32')
    assert sr==16000 and x.ndim==1
    return x

def evaluate(row, net, out, demo):
    clean,noisy=map(read_audio,(row['clean'],row['noisy']))
    assert clean.shape==noisy.shape
    name=row['id']
    result={'id':name, 'speaker':name.split('_')[0]}
    if demo:
        sf.write(out/f'{name}_clean.wav',clean,16000,subtype='FLOAT')
    for mode in MODES:
        signal=noisy if mode=='noisy' else enhance(net,noisy,mode)
        assert np.isfinite(signal).all()
        result[mode+'_pesq']=pesq(16000,clean,signal,'wb')
        result[mode+'_stoi']=stoi(clean,signal,16000,extended=False)
        if demo:
            sf.write(out/f'{name}_{mode}.wav',signal,16000,subtype='FLOAT')
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',default='QC-GAN')
    parser.add_argument('--data',default='test.parquet')
    parser.add_argument('--out',default='results')
    parser.add_argument('--limit',type=int,default=824,choices=range(1,825),metavar='N')
    parser.add_argument('--skip',type=int,default=0)
    parser.add_argument('--parts',type=int,default=1)
    parser.add_argument('--part',type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    net=load_model(args.repo,'cuda' if torch.cuda.is_available() else 'cpu')
    table=pq.read_table(args.data)
    assert len(table)==824 and len(set(table['id'].to_pylist()))==824
    order=np.random.default_rng(2026).permutation(824)[:args.limit]
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    start=time.time()
    with (out/f'part{args.part}.csv').open('w',newline='') as f:
        for k,i in enumerate(order[args.skip+args.part::args.parts]):
            row=table.slice(int(i),1).to_pylist()[0]
            result=evaluate(row,net,out,i in order[:2])
            if not k:
                writer=csv.DictWriter(f,fieldnames=result.keys())
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            if k%10==0:
                print(args.part,k+1,round(time.time()-start,2),row['id'],flush=True)

if __name__=='__main__':
    main()
