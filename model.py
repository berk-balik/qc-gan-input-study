"""Frozen QC-GAN Tiny. Only channel 0 changes across inference conditions."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch

def load_model(root, device):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    from models.generator import QuaternionGenerator
    checkpoint = root/'checkpoints/QC-GAN-35k/best.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == '0cb11668517f23a714f60e87ccf72239aa0ea320087964eed399d4a469d49bbe'
    scalar = np._core.multiarray.scalar
    with torch.serialization.safe_globals([(scalar,'numpy.core.multiarray.scalar'), np.dtype,
                                          type(np.dtype('float64')),type(np.dtype('float32'))]):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net = QuaternionGenerator(str(root/'configs/QC-GAN-35k.yaml'))
    net.load_state_dict(state['generator_state_dict'])
    # Independent attention batches avoid materializing all score matrices at once.
    from core_qnn.quaternion_attention import QuaternionMultiHeadAttention
    for layer in net.modules():
        if isinstance(layer, QuaternionMultiHeadAttention):
            layer.forward = chunked(layer.forward, 2 if str(device) == "cpu" else 16)
    return net.eval().to(device)

def features(z, mode):
    mag = z.abs().clamp_min(1e-8)
    log = mag.log()
    delta = torch.zeros_like(log)
    if mode == 'time':
        delta[:,1:] = log.diff(dim=1)
    elif mode == 'freq':
        delta[1:] = log.diff(dim=0)
    elif mode != 'zero':
        raise ValueError(mode)
    return torch.stack((delta, log, z.real/mag, z.imag/mag)).transpose(1,2)[None]

@torch.inference_mode()
def enhance(net, audio, mode):
    x = torch.as_tensor(audio,device=next(net.parameters()).device)
    c = (x.numel()/(x.square().sum()+1e-8)).sqrt()
    w = torch.hann_window(400,device=x.device)
    z = torch.stft(x*c,400,100,window=w,return_complex=True)
    a,b = net(features(z,mode),z.abs().pow(.3)[None,None],z.angle()[None,None])
    s = torch.complex(a.clamp(-10,10),b.clamp(-10,10))[0,0]
    s = torch.polar((s.abs()+1e-8).clamp_max(10).pow(1/.3),s.angle())
    return (torch.istft(s,400,100,window=w,length=len(x))/c).cpu().numpy()

def chunked(forward, size):
    def apply(query):
        return torch.cat([forward(q) for q in query.split(size, dim=0)], dim=0)
    return apply
