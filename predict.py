"""Offline, stateless, one-passage detector. Run from this folder."""
from select_model import *
from audit import route
import structure,robust
from functools import lru_cache
table=json.loads(Path('router.json').read_text())
cfg=json.loads(Path('weights.json').read_text())
sel=json.loads(Path('selection.json').read_text())
@lru_cache(maxsize=4)
def load_models(lang):
    # Only load trusted, locally trained files.
    md=[joblib.load(lang+'.'+v+'.joblib') for v in VIEWS]
    md[2][2].n_jobs=1
    return md
def detect(text):
    if not isinstance(text,str) or not text.strip():raise ValueError('A single nonempty passage is required')
    lang=route(text,table)
    if lang is None: # no known alphabetic evidence
        return 0
    raw,cleaner,stats,risk,st=load_models(lang)
    row=np.concatenate([predict_view(raw,vector([text],'raw'),'raw')[0],
        predict_view(cleaner,vector([text],'clean'),'clean')[0],
        predict_view(stats,np.array([both(text)]),'style')[0],
        robust.evaluate(risk,robust.encode([text]))[0],
        [structure.apply_one(m,x)[0] for m,x in zip(st,structure.inputs([text]))]])
    method,th=sel[lang]
    return int(candidates(row.reshape(1,1,-1),cfg[lang])[0,0,LABELS.index(method)]>=th)
if __name__=='__main__':
    print(detect(sys.stdin.read()))
