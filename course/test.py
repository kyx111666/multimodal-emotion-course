import sys,tempfile,shutil
from pathlib import Path
sys.path.insert(0,'src')
import engine as e
import numpy as np
def mock():
    rng=np.random.default_rng(42);n=140
    d=dict(y=np.tile(np.arange(7),20),source=np.arange(n)%3,group=np.arange(n)//2,fold=np.arange(n)//28)
    for k,t in zip('fag',[3,8,8]):
        d[k]=rng.normal(size=(n,t,9)).astype('f');d[k+'m']=np.ones((n,t),bool);d[k+'t']=rng.random((n,t)).astype('f')
    d['f'][::19]=0;d['fm'][::19]=False
    return d
if __name__=='__main__':
 d=mock();e.check(d,True)
 for error in ['group','fold','y','f']:
    broken={k:v.copy() for k,v in d.items()}
    if error=='group':broken['group'][0]=broken['group'][-1]
    if error=='fold':broken['fold'][0]=4
    if error=='y':broken['y'][0]=7
    if error=='f':broken['f'][0]=np.nan
    try:e.check(broken,True)
    except AssertionError:pass
    else:raise RuntimeError(error)
 with tempfile.TemporaryDirectory()as tmp:
    temp=Path(tmp);p=temp/'mock.npz';np.savez(p,**d)
    for kind in ('GPU','CPU'):
        c=e.setup(p,e.file_sha(p),temp,kind,True);e.preflight(c);e.launch(c);result=e.finish(c)
        resume=temp/('Course_'+kind+'_Resume.bin')
        c2=e.setup(p,e.file_sha(p),temp/'moved',kind,True,resume)
        e.launch(c2);r=e.finish(c2)
        for k in ('means.csv','states.csv','selection.csv'):assert (Path(c2['folder'])/k).read_bytes()==(Path(c['folder'])/k).read_bytes()
        print('SYNTHETIC PASS',kind)
