"""Run from the frozen Archaic folder. Python evaluate_task2.py path/to/2_test.json output_dir"""
import json,sys,zipfile,hashlib,time
from pathlib import Path
def records(path):
    dec=json.JSONDecoder()
    with open(path,encoding='utf-8-sig') as f:
        buf=''
        def more():
            nonlocal buf
            chunk=f.read(16384)
            if not chunk: raise ValueError('Unexpected end of input')
            buf+=chunk
        def trim():
            nonlocal buf
            buf=buf.lstrip()
            while not buf:
                more()
                buf=buf.lstrip()
        trim()
        assert buf.startswith('[')
        buf=buf[1:]
        while True:
            trim()
            while True:
                try: obj,end=dec.raw_decode(buf)
                except json.JSONDecodeError: more()
                else: break
            buf=buf[end:]
            yield obj
            trim()
            if buf[0]==']':
                assert not (buf[1:]+f.read()).strip()
                return
            assert buf[0]==','
            buf=buf[1:]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(src,out):
    with zipfile.ZipFile(out/'Task2_Codabench.zip') as z:
        assert z.namelist()==['prediction.json'] and z.testzip() is None
        b=z.read('prediction.json')
        assert b==(out/'prediction.json').read_bytes()
    pred=json.loads(b)
    assert type(pred) is list
    seen=set()
    for r,p in zip(records(src),pred,strict=True):
        assert set(p)=={'id','label'} and type(p['id'])==type(r['id']) and p['id']==r['id']
        assert p['id'] not in seen and type(p['label']) is int and p['label'] in (0,1)
        seen.add(p['id'])
    print('Validated',len(seen),'unique ids in order, binary integer labels and ZIP layout',flush=True)
    print('prediction.json SHA256',sha(out/'prediction.json'))
if __name__=='__main__':
    from predict import detect
    src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    start=time.monotonic()
    print('Input SHA256',sha(src),flush=True)
    with (out/'prediction.partial').open('w',encoding='utf8',newline='\n') as f:
        f.write('[\n')
        for i,r in enumerate(records(src),1):
            y=detect(r['text'])
            assert type(y) is int and y in (0,1)
            if i>1:f.write(',\n')
            json.dump(dict(id=r['id'],label=y),f,ensure_ascii=False)
            if i%500==0 or i==1:
                f.flush()
                print(i,round(time.monotonic()-start,1),flush=True)
        f.write('\n]\n')
    (out/'prediction.partial').replace(out/'prediction.json')
    with zipfile.ZipFile(out/'Task2_Codabench.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(out/'prediction.json','prediction.json')
    validate(src,out)
