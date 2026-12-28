"""Run only on the competition training JSON, in a fresh copy of the project."""
from pathlib import Path
import subprocess,sys
if __name__=='__main__':
    assert Path('2_train.json').is_file()
    def run(s):
        print(s,flush=True)
        subprocess.run([sys.executable,'-u',*s.split()],check=True)
    for s in ['features.py','split.py','audit.py']:run(s)
    for stage in ['dev','hold','fit']:
        for s in ['models.py '+stage+' style raw clean','robust.py '+stage,'structure.py '+stage]:run(s)
        if stage=='dev':
            run('blend.py');run('select_model.py')
        if stage=='hold':
            run('report.py');run('ablate.py')
    run('verify.py')
