"""Download public metadata and the Pham distribution. Never execute downloaded code."""
import hashlib, json, re, subprocess, urllib.parse, zipfile
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/raw/v2'
REPO = 'https://api.github.com/repos/isi-vista/BusterNet'
DRIVE_ID = '1IDUgcoUeonBxx2rASX-_QwV9fhbtqdY8'


def curl(url, *args):
    return subprocess.check_output(['curl.exe','-fsSL','--proto','=https','--retry','3',*args,url])


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Form(HTMLParser):
    def __init__(self):
        super().__init__()
        self.params = {}
        self.action = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form' and a.get('id') == 'download-form':
            self.action = a['action']
        if tag == 'input' and a.get('type') == 'hidden':
            self.params[a['name']] = a.get('value','')


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    pin = DEST/'revision.txt'
    if not pin.exists():
        pin.write_text('1ab82546c661e9b9ee1f600bbfc462b06249e768')
    rev = pin.read_text().strip()
    for rec in json.loads(curl(REPO+'/contents/Data/CASIA-CMFD?ref='+rev)):
        if rec['name'] not in ('positive_samples.ids','negative_samples.ids','negative_samples.unique.ids',
                               'BusterNetOnCASIA.ipynb','GT_Mask.tar.gz','ReadMe.md'):
            continue
        p = DEST/rec['name']
        raw = p.read_bytes() if p.exists() else curl(rec['download_url'])
        if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=rec['sha']:
            raise ValueError(p)
        if not p.exists():
            p.write_bytes(raw)
        print(p.name,len(raw),sha(p),flush=True)
    p = DEST/'CASIA2.0_revised.zip'
    if not p.exists():
        form = Form()
        form.feed(curl('https://drive.google.com/uc?export=download&id='+DRIVE_ID,
                       '--max-filesize','50000').decode())
        if form.action != 'https://drive.usercontent.google.com/download' or form.params.get('id') != DRIVE_ID:
            raise RuntimeError('Unexpected Google Drive response; verify public source manually')
        tmp = p.with_suffix('.zip.part')
        url = form.action+'?'+urllib.parse.urlencode(form.params)
        subprocess.run(['curl.exe','-fsSL','--proto','=https','--retry','3','-C','-','-o',str(tmp),url],check=False)
        if not zipfile.is_zipfile(tmp):
            raise ValueError('Not a complete ZIP; check public link or resume')
        tmp.rename(p)
    digest=sha(p)
    if digest!='288655891ca7b74fffd7f45163fe3283d953d10e1b3a54fe6499369aac603a11':
        raise ValueError('ZIP differs from local reference, review version before extraction')
    print(p.name,p.stat().st_size,digest)


if __name__ == '__main__':
    main()
