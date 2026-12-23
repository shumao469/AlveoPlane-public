"""Run full-volume inference and export physical endpoints for Slicer."""
import argparse
import tempfile
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True);p.add_argument('--output-json',required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--fold',type=int,choices=range(5))
    a=p.parse_args()
    target=Path(a.output_json)
    if target.exists(): raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='alveoplane_',dir=str(target.parent.resolve())) as tmp:
        source=Path(tmp)/'predictions.json'
        cmd=[sys.executable,str(Path(__file__).with_name('predict_full_cbct.py')),
             '--image',a.image,'--output-json',str(source),'--device',a.device]
        if a.fold is not None: cmd.extend(['--fold',str(a.fold)])
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,str(Path(__file__).with_name('export_review_geometry.py')),
            '--image',a.image,'--predictions',str(source),'--output',str(target),'--device',a.device],check=True)
    print('Slicer review JSON saved:',target)

if __name__=='__main__': main()
