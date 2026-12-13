"""Independent checks for the full 824-record experiment."""
from pathlib import Path
import numpy as np
import soundfile as sf
from analysis import read,labels,MODES
from extend import sisdr
from model import features,torch

def main():
    z=torch.tensor([[1+0j,2j],[2+0j,-4j]])
    t,f,b=[features(z,m)[0] for m in ('time','freq','zero')]
    assert torch.equal(t[1:],f[1:]) and torch.equal(t[1:],b[1:])
    assert not torch.count_nonzero(b[0])
    assert torch.allclose(t[0],torch.tensor([[0.,0.],[1.,1.]])*np.log(2.))
    assert torch.allclose(f[0],torch.tensor([[0.,1.],[0.,1.]])*np.log(2.))
    x=np.array([1.,-1.,1.,-1.])
    y=x+np.array([1.,1.,-1.,-1.])
    assert abs(sisdr(x,y))<1e-10 and abs(sisdr(x,-5*y+7))<1e-10
    out=Path('results')
    rows=read([out/'all_scores.csv'])
    data=labels()
    assert rows.keys()==data.keys() and len(rows)==824
    for k,r in rows.items():
        assert (r['noise'],r['snr_db'])==data[k]
        for m in MODES[1:]:
            assert r[m+'_seconds']>0
            assert np.isclose(r[m+'_rtf']*r['seconds'],r[m+'_seconds'])
    for wav in out.glob('*_clean.wav'):
        key=wav.stem[:-6]
        ref,sr=sf.read(wav)
        assert sr==16000
        for m in MODES:
            est,sr=sf.read(out/f'{key}_{m}.wav')
            assert sr==16000 and len(est)==len(ref)
            # Equivalent SI-SDR from squared correlation of centered vectors.
            r2=np.corrcoef(ref,est)[0,1]**2
            np.testing.assert_allclose(10*np.log10(r2/(1-r2)),rows[key][m+'_sisdr'],atol=1e-4)
    print('Passed: input channels, SI-SDR, matching 824 IDs, RTF and sample audio.')
if __name__=='__main__':main()
