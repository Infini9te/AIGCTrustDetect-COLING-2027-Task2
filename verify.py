from predict import *
g=data()
for lang in LANG:
    t=[s for r in g if r[0]==lang for s in r[1:]][:12]
    p=list(map(detect,t))
    assert p==list(map(detect,reversed(t)))[::-1]
    assert set(p)<={0,1}
    print(lang,p,flush=True)
try:detect(['a','b'])
except ValueError:pass
else:raise AssertionError
print('Passed 48 one-text checks in both orders and rejected list input.')
