"""Run one complete test example in class, without retraining."""
from pathlib import Path
import argparse
import pyarrow.parquet as pq
from evaluate import evaluate, load_model, torch, MODES

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--id',default='p257_191')
    parser.add_argument('--repo',default='QC-GAN')
    parser.add_argument('--data',default='test.parquet')
    args=parser.parse_args()
    rows=pq.read_table(args.data,filters=[('id','=',args.id)]).to_pylist()
    if len(rows)!=1:
        raise ValueError('Test kimliği bulunamadı. scores.csv içinden bir kimlik seçin.')
    torch.set_num_threads(1)
    model=load_model(args.repo,'cuda' if torch.cuda.is_available() else 'cpu')
    out=Path('demo')
    out.mkdir(exist_ok=True)
    result=evaluate(rows[0],model,out,True)
    for m in MODES:
        print(f"{m:7s} PESQ {result[m+'_pesq']:.4f}  STOI {result[m+'_stoi']:.4f}")

if __name__=='__main__':
    main()
