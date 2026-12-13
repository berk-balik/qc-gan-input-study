"""Fetch pinned upstream code and the official test split only."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib
from zipfile import ZipFile
import shutil

commit='03c29f98cdf2de6643d01be7489d2319e04e85af'
data='4497db342d7312978c45690591fda86117831940'
if not Path('QC-GAN').exists():
    urlretrieve('https://codeload.github.com/asahi-research/QC-GAN/zip/'+commit,'upstream.zip')
    with ZipFile('upstream.zip') as archive:
        archive.extractall()
    shutil.move('QC-GAN-'+commit,'QC-GAN')
    Path('upstream.zip').unlink()
path=Path('test.parquet')
digest='08b43dbea4a15a5f3067233f5cb2de3e5c9a600a3ae5b969661740778f642c87'
if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
    urlretrieve('https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k/resolve/'+data+'/data/test-00000-of-00001.parquet',path)
if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
    raise ValueError('Test dosyası eksik veya bozuk.')
print('Model ve test verileri hazır.')
