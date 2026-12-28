"""Independent checks in disposable directories. No input is modified."""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
e=root/'evidence'
def require(condition,msg):
    if not condition: raise RuntimeError(msg)
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def run(folder,*args):
    subprocess.run([sys.executable,'-u',*args],cwd=folder,check=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['selection','predict','train'])
    parser.add_argument('data',nargs='?',type=Path)
    opt=parser.parse_args()
    if opt.mode!='selection' and not opt.data:parser.error('supply the official JSON path')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for f in root.glob('*.py'):shutil.copyfile(f,d/f.name)
        if opt.mode=='selection':
            for f in e.glob('*.npy'):shutil.copyfile(f,d/f.name)
            shutil.copyfile(root/'weights.json',d/'weights.json')
            run(d,'select_model.py')
            import pandas as pd
            a,b=[pd.read_csv(q/'thresholds.csv') for q in [e,d]]
            require(len(a)==640,'Unexpected grid size')
            pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-12)
            require(json.loads((d/'selection.json').read_text())==json.loads((root/'selection.json').read_text()),'Selection differs')
            print('PASS: 640 threshold evaluations and all four selected configurations reproduced.')
        elif opt.mode=='predict':
            src=opt.data.resolve()
            require(digest(src)=='45d9d3d405680b63881de039e69f568f1f0035aa04a0d2f85699f5fecb4c6d4e','Test file differs from original bytes')
            for f in [*(root/'checkpoints').glob('*.joblib'),root/'selection.json',root/'weights.json',root/'router.json']:shutil.copyfile(f,d/f.name)
            run(d,'evaluate_task2.py',str(src),'out')
            require((d/'out/prediction.json').read_bytes()==(e/'prediction.json').read_bytes(),'Prediction mismatch')
            print('PASS: exact byte match to archived prediction.json.')
        else:
            shutil.copyfile(opt.data,d/'2_train.json')
            run(d,'reproduce.py')
            require(json.loads((d/'selection.json').read_text())==json.loads((root/'selection.json').read_text()),'Selection differs')
            print('PASS: training pipeline completed and selection matched.')
if __name__=='__main__':main()
