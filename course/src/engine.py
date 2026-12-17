"""Course implementation. Only numeric development arrays are accepted."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import csv, io, json, math, sys, time, hashlib, warnings, zipfile, platform, contextlib
from pathlib import Path
import numpy as np

LABELS='anger disgust fear happy neutral sad surprise'.split()
SOURCES=['CAER','DFEW','MAFW']
MODES='G A F GA GF AF GAF'.split()
HEADS=MODES+['WideAF','Direct']
RULES=['Late','Margin','Confidence']
LRATES=[.001,.0005]
GRID={'Ridge':[.001,.0001],'SVM':[.1,1.],'LR':[1.,10.]}
CUTS=[.5,.8]
RATIOS=[2.,1.]
SEEDS=[17,42,2026]
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,d):
    p=Path(p);tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(d,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(p)
def writecsv(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def arrays(path):
    with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}
def check(d,small=False):
    assert set(d)==set('y fold source group f fm ft a am at g gm gt'.split())
    y=d['y'];n=len(y)
    for k in ['fold','group','source','y']:
        assert d[k].shape==(n,) and d[k].dtype.kind in 'iu'
    assert set(d['fold'])==set(range(5)) and set(d['source'])==set(range(3))
    assert len(set(zip(d['group'],d['fold'])))==len(np.unique(d['group']))
    assert all(set(y[d['fold']==j])==set(range(7))for j in range(5))
    for k,(t,h) in zip('fag',[(3,512),(8,768),(8,384)]):
        mask=d[k+'m'];ts=d[k+'t'];x=d[k]
        assert mask.dtype==bool and mask.shape==ts.shape==x.shape[:2]==(n,t)
        assert x.dtype==np.float32 and ts.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(ts).all()
        assert (x[~mask]==0).all() and (ts[mask]>=0).all() and (ts[mask]<=1).all()
        if not small:assert x.shape==(n,t,h)
def split(d,outer):
    fold=d['fold'];test=fold==outer;val=fold==(outer+1)%5
    fit=~(test|val)
    parts=[np.flatnonzero(x) for x in [fit,val,~test,test]]
    for ix,iq in [(0,1),(0,3),(1,3),(2,3)]:
        assert not np.intersect1d(d['group'][parts[ix]],d['group'][parts[iq]]).size
    assert np.array_equal(np.sort(np.r_[parts[0],parts[1]]),parts[2])
    return parts
def weights(y):
    n=np.bincount(y,minlength=7);assert (n>0).all()
    v=n**(-.5);return v/v.mean()
def stats(y,p):
    a=p.argmax(1) if p.ndim==2 else p
    mat=np.bincount(7*y+a,minlength=49).reshape(7,7)
    tp=mat.diagonal();s=mat.sum(1);t=mat.sum(0)
    f1=2*tp/np.maximum(s+t,1);rec=tp/np.maximum(s,1);pre=tp/np.maximum(t,1)
    z=dict(macro_f1=float(f1.mean()),uar=float(rec.mean()),accuracy=float((a==y).mean()))
    return z,(s,t,pre,rec,f1,mat)
def prob_stats(y,p):
    assert np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1,atol=1e-6)
    prob=p.max(1);hit=p.argmax(1)==y
    ece=np.abs(np.bincount(np.minimum((15*prob).astype(int),14),weights=hit-prob,minlength=15)).sum()/len(y)
    return dict(nll=float(loss(y,p).mean()),brier=float(np.mean(((p-np.eye(7)[y])**2).sum(1))),ece=float(ece))
def loss(y,p):return -np.log(np.maximum(p[np.arange(len(y)),y],1e-15))
def margin(p):
    t=np.sort(p,axis=1);return t[:,-1]-t[:,-2]
def combine(rule,par,h):
    a=h['AF'];q=h['GAF']
    if rule=='Late':return (par*a+h['G'])/(par+1)
    mask=(margin(a) if rule=='Margin' else a.max(1))<=par
    return np.where(mask[:,None],q,a)
def pick(y,candidates):
    scores=[dict(value=float(v),**stats(y,p)[0]) for v,p in candidates]
    assert len(scores)==2
    win=max(range(2),key=lambda j:(scores[j]['macro_f1'],scores[j]['uar'],-j))
    return dict(candidates=scores,selected=scores[win]['value'],index=win)
def choose_rules(y,h):
    # Derive confidence cutoffs on the inner validation set only, at the same two coverage levels.
    a=h['AF'];m=margin(a)
    confidence=np.sort(a.max(1))
    n=[int((m<=t).sum()) for t in CUTS]
    conf=[float(confidence[k-1])if k else -1. for k in n]
    z={}
    for rule,grid in [('Margin',CUTS),('Confidence',conf),('Late',RATIOS)]:
        z[rule]=pick(y,[(v,combine(rule,v,h))for v in grid])
    z['Confidence']['target_counts']=n
    z['Confidence']['actual_counts']=[int((a.max(1)<=t).sum())for t in conf]
    return z
def pooled(d,k):
    mask=d[k+'m'];p=(d[k]*mask[...,None]).sum(1,dtype=np.float64)/np.maximum(1,mask.sum(1,keepdims=True))
    return p,mask.any(1)
def linear_data(pools,arm,fit,query):
    out=[]
    for k in arm.lower():
        x,ok=pools[k];mean=x[fit[ok[fit]]].mean(0)
        block=x[np.r_[fit,query]]-mean;block[~ok[np.r_[fit,query]]]=0
        out.append(block/np.maximum(np.linalg.norm(block,axis=1,keepdims=True),1e-12))
    x=np.ascontiguousarray(np.concatenate(out,axis=1)/np.sqrt(len(arm)))
    return x[:len(fit)],x[len(fit):]
def linear_fit(kind,v,y,x,xt):
    from sklearn.linear_model import Ridge,LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.exceptions import ConvergenceWarning
    w=weights(y)[y];target=y
    if kind=='Ridge':
        model=Ridge(alpha=v,solver='cholesky');target=np.eye(7)[y];w=w/w.sum()
    elif kind=='SVM':model=LinearSVC(C=v,dual=False,random_state=42,max_iter=5000,tol=1e-4)
    else:model=LogisticRegression(C=v,solver='lbfgs',max_iter=2500,tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(x,target,sample_weight=w)
    out=model.predict(xt) if kind=='Ridge' else model.decision_function(xt) if kind=='SVM' else model.predict_proba(xt)
    assert out.shape==(len(xt),7) and np.isfinite(out).all()
    return out
def classic(d,pools,outer,logfile,info):
    fit,val,train,test=split(d,outer);sel={};out={}
    for arm in MODES:
        x,q=linear_data(pools,arm,fit,val)
        for k,grid in GRID.items():
            sel[k+'_'+arm]=pick(d['y'][val],[(v,linear_fit(k,v,d['y'][fit],x,q)) for v in grid])
        print('Inner',outer,arm,flush=True)
    dump(logfile,dict(**info,selection=sel))
    for arm in MODES:
        x,q=linear_data(pools,arm,train,test)
        for k in GRID:
            name=k+'_'+arm
            out[name]=linear_fit(k,sel[name]['selected'],d['y'][train],x,q)
        print('Refit',outer,arm,flush=True)
    return out

class Neural:
    """One isolated worker per device. No tensor is shared across processes."""
    def __init__(self,d,device,small):
        import torch
        self.device=device;self.d=d
        self.width,self.hidden,self.wide,self.batch,self.epochs=(8,16,24,64,2) if small else (256,2207,3484,128,30)
        self.bank={}
        for k in 'fga':
            x,mask,t=[torch.as_tensor(d[k+suffix],device=device) for suffix in ['','m','t']]
            scale=10000**(-torch.arange(0,self.width,2,device=device)/self.width)
            phase=2*math.pi*t.clamp_min(0).unsqueeze(2)*scale
            pe=torch.stack((phase.sin(),phase.cos()),dim=-1).flatten(-2)
            self.bank[k]=(x,mask.float().unsqueeze(2)/mask.sum(1).clamp_min(1)[:,None,None],pe)
        self.g,self.ok=pooled(d,'g')
    def network(self,arm,seed):
        import torch
        from torch import nn
        width,h=self.width,self.hidden
        keys='af' if arm=='WideAF' else arm.lower()
        torch.manual_seed(seed)
        # Common initialization, including the output bias and retained hidden columns.
        proj={k:nn.Sequential(nn.Linear(self.bank[k][0].shape[-1],width),nn.LayerNorm(width))for k in 'fga'}
        mid=nn.Linear(width*3,h);last=nn.Linear(h,7)
        chosen=[k for k in 'fga' if k in keys]
        n=self.wide if arm=='WideAF' else h
        model=nn.ModuleDict({**{k:proj[k] for k in chosen},'mid':nn.Linear(width*len(keys),n),'out':nn.Linear(n,7)})
        with torch.no_grad():
            model['mid'].weight[:h].copy_(torch.cat([b for k,b in zip('fga',mid.weight.split(width,1)) if k in keys],1))
            model['mid'].bias[:h].copy_(mid.bias)
            model['out'].weight[:,:h].copy_(last.weight);model['out'].weight[:,h:].zero_()
            model['out'].bias.copy_(last.bias)
        def forward(idx):
            parts=[]
            for k in chosen:
                x,mask,pe=self.bank[k]
                parts.append(((model[k](x[idx])+pe[idx])*mask[idx]).sum(1))
            return model['out'](nn.functional.gelu(model['mid'](torch.cat(parts,dim=1))))
        return model.to(self.device),forward
    def phase(self,fit,query,seed,requested):
        import torch
        from torch import nn
        dev=self.device
        # Local indices prevent access to held-out labels in the optimizer.
        y=self.d['y'][fit];target=torch.as_tensor(y,device=dev)
        w=torch.as_tensor(weights(y),device=dev,dtype=torch.float32)
        tr=torch.as_tensor(fit,device=dev);te=torch.as_tensor(query,device=dev)
        orders=[torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed+ep+1)).to(dev)for ep in range(self.epochs)]
        probs={};logs=[];base=None
        def infer(fn,ix):
            with torch.no_grad():return torch.cat([fn(b) for b in ix.split(512)]).detach()
        for arm in HEADS:
            for rate in requested[arm]:
                start=time.monotonic()
                if arm!='Direct':
                    model,fn=self.network(arm,seed)
                else:
                    assert base is not None and not base.requires_grad
                    ref=self.g[fit[self.ok[fit]]]
                    z=(self.g-ref.mean(0))/np.maximum(ref.std(0),.001)
                    z[~self.ok]=0
                    g=torch.as_tensor(z,dtype=torch.float32,device=dev)
                    torch.manual_seed(seed)
                    model=nn.Sequential(nn.Linear(g.shape[1],self.width),nn.GELU(),nn.Linear(self.width,7))
                    nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
                    model=model.to(dev)
                    def fn(idx):return base[idx]+model(g[idx])
                    assert torch.equal(infer(fn,tr[:8]),base[tr[:8]])
                opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.01,foreach=True)
                history=[]
                for ep,order in enumerate(orders,1):
                    factor=ep/3 if ep<=3 else .5*(1+math.cos(math.pi*(ep-4)/26))
                    for group in opt.param_groups:group['lr']=rate*factor
                    model.train()
                    acc=torch.zeros(2,device=dev)
                    for b in order.split(self.batch):
                        opt.zero_grad(set_to_none=True)
                        yy=target[b];logits=fn(tr[b])
                        ce=nn.functional.cross_entropy(logits,yy,weight=w)
                        ce.backward();opt.step()
                        mass=w[yy].sum()
                        acc[0]+=ce.detach()*mass;acc[1]+=mass
                    value=float((acc[0]/acc[1]).item())
                    if not math.isfinite(value):raise ArithmeticError('Non-finite training loss')
                    history.append(value)
                model.eval()
                if arm=='AF' and rate==LRATES[0]:
                    base=infer(fn,torch.arange(len(self.d['y']),device=dev))
                    scores=base[te]
                else:scores=infer(fn,te)
                p=scores.double().softmax(1).cpu().numpy()
                assert np.isfinite(p).all()
                probs[arm,rate]=p
                logs.append(dict(arm=arm,lr=rate,params=sum(u.numel() for u in model.parameters()),
                                 seconds=round(time.monotonic()-start,3),ce=history))
                print(arm,rate,'seconds',logs[-1]['seconds'],flush=True)
                del opt,model,fn
        return probs,logs
    def run(self,outer,seed,logfile,info):
        d=self.d;fit,val,train,test=split(d,outer)
        valp,log=self.phase(fit,val,seed,{k:LRATES for k in HEADS})
        sel={k:pick(d['y'][val],[(v,valp[k,v])for v in LRATES])for k in HEADS}
        anchor={k:valp[k,LRATES[0]]for k in HEADS}
        sel.update(choose_rules(d['y'][val],anchor))
        dump(logfile,dict(**info,selection=sel,inner_log=log))
        # Refit the matched reference + each selected configuration, deduplicating identical jobs.
        need={k:list(dict.fromkeys([LRATES[0],sel[k]['selected']]))for k in HEADS}
        p,history=self.phase(train,test,seed,need)
        anchor={k:p[k,LRATES[0]] for k in HEADS}
        out={**anchor,**{'Tuned_'+k:p[k,sel[k]['selected']] for k in HEADS}}
        for rule in RULES:out[rule]=combine(rule,sel[rule]['selected'],anchor)
        out['Late2']=combine('Late',2.,anchor)
        out['Margin50']=combine('Margin',.5,anchor)
        out['Margin80']=combine('Margin',.8,anchor)
        big=margin(out['AF'])>.5
        assert np.array_equal(out['Late2'][big].argmax(1),out['AF'][big].argmax(1))
        assert np.array_equal(out['Margin50'][big],out['AF'][big])
        dump(logfile,dict(**info,selection=sel,inner_log=log,refit_log=history))
        return out

def isprob(k):return not k.startswith(('Ridge_','SVM_'))
def expected(kind):
    if kind=='GPU':return set(HEADS+['Tuned_'+k for k in HEADS]+RULES+['Late2','Margin50','Margin80'])
    return {k+'_'+m for k in GRID for m in MODES}
def jobs(kind):
    return [(s,k)for s in (SEEDS if kind=='GPU' else [42])for k in range(5)]
def jobname(seed,outer):return 's%d_f%d'%(seed,outer)
def checkjob(d,kind,seed,outer,a,record,key):
    ix=split(d,outer)[3]
    assert set(a)==expected(kind)|{'rows'} and np.array_equal(a['rows'],ix)
    assert (record['key'],record['seed'],record['outer'])==(key,seed,outer)
    assert len(record['selection'])==(12 if kind=='GPU' else 21)
    for item in record['selection'].values():
        c=item['candidates'];assert len(c)==2
        j=max(range(2),key=lambda j:(c[j]['macro_f1'],c[j]['uar'],-j))
        assert item['index']==j and item['selected']==c[j]['value']
    for k in expected(kind):
        p=a[k];assert p.shape==(len(ix),7) and np.isfinite(p).all()
        if isprob(k):assert p.min()>=0 and np.allclose(p.sum(1),1)
    if kind=='GPU':
        for k in RULES:
            assert np.array_equal(a[k],combine(k,record['selection'][k]['selected'],a))
        for k,rule,v in [('Late2','Late',2.),('Margin50','Margin',.5),('Margin80','Margin',.8)]:
            assert np.array_equal(a[k],combine(rule,v,a))
        assert len(record['inner_log'])==18
        assert { (j['arm'],j['lr']) for j in record['inner_log']}=={(h,v)for h in HEADS for v in LRATES}
        need={(h,v)for h in HEADS for v in (LRATES[0],record['selection'][h]['selected'])}
        assert {(j['arm'],j['lr']) for j in record['refit_log']}==need
        assert len(record['refit_log'])==len(need)
        for j in record['inner_log']+record['refit_log']:
            assert len(j['ce'])==(2 if d['g'].shape[-1]==9 else 30) and np.isfinite(j['ce']).all()
        for head in HEADS:
            if not record['selection'][head]['index']:assert np.array_equal(a[head],a['Tuned_'+head])
def readjob(folder,d,kind,s,k,key):
    f=folder/jobname(s,k)
    raw=f.with_suffix('.npz').read_bytes();info=json.loads(f.with_suffix('.json').read_text())
    assert sha(raw)==info['oof_sha256']
    a=arrays(io.BytesIO(raw));checkjob(d,kind,s,k,a,info,key)
    return a,info
def worker(config,tasks):
    c=json.loads(Path(config).read_text())
    kind=c['kind'];small=c['small'];folder=Path(c['folder'])
    d=arrays(c['data']);check(d,small)
    env=dict(python=platform.python_version(),numpy=np.__version__,slot=os.environ.get('CUDA_VISIBLE_DEVICES','cpu'))
    if kind=='GPU':
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        device='cpu' if small else 'cuda:0'
        if not small:
            assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
            torch.backends.cuda.matmul.allow_tf32=False
        env.update(torch=str(torch.__version__),device='mock' if small else torch.cuda.get_device_name(0))
        engine=Neural(d,device,small)
    else:
        import sklearn
        env.update(sklearn=sklearn.__version__)
        pools={k:pooled(d,k)for k in 'gaf'}
    for s,k in tasks:
        name=jobname(s,k);p=folder/name
        if p.with_suffix('.json').exists():
            readjob(folder,d,kind,s,k,c['key']);continue
        print('Start',name,flush=True)
        parts=split(d,k)
        info=dict(key=c['key'],outer=k,seed=s,environment=env,inner_fold=(k+1)%5,
                  sizes=[len(g)for g in parts],index_hashes=[sha(g.astype('<i8').tobytes()) for g in parts])
        logfile=folder/(name+'.selection')
        if kind=='GPU':a=engine.run(k,s,logfile,info)
        else:a=classic(d,pools,k,logfile,info)
        a['rows']=parts[3]
        buf=io.BytesIO();np.savez_compressed(buf,**a);raw=buf.getvalue()
        info=json.loads(logfile.read_text());info['oof_sha256']=sha(raw)
        checkjob(d,kind,s,k,a,info,c['key'])
        p.with_suffix('.npz').write_bytes(raw);dump(p.with_suffix('.json'),info)
        print('Done',name,flush=True)

def summarize(c,d):
    kind=c['kind'];folder=Path(c['folder']);key=c['key'];y=d['y'];n=len(y)
    metrics=[];classes=[];confusions=[];changes=[];bands=[];reliability=[];choices=[];sources=[];usage=[]
    for seed in (SEEDS if kind=='GPU' else [42]):
        out={k:np.empty((n,7)) for k in sorted(expected(kind))};seen=np.zeros(n,int)
        use={k:np.zeros(n,bool)for k in ('Margin','Confidence','Margin50','Margin80')}
        for outer in range(5):
            a,r=readjob(folder,d,kind,seed,outer,key);idx=a['rows'];seen[idx]+=1
            for k in out:out[k][idx]=a[k]
            for name,v in r['selection'].items():
                for j,score in enumerate(v['candidates']):
                    choices.append(dict(seed=seed,outer=outer,inner=r['inner_fold'],method=name,chosen=int(j==v['index']),**score))
            if kind=='GPU':
                for k in use:
                    t={'Margin50':.5,'Margin80':.8}.get(k)
                    if t is None:t=r['selection'][k]['selected']
                    mask=(a['AF'].max(1) if k=='Confidence' else margin(a['AF']))<=t
                    use[k][idx]=mask
                    usage.append(dict(seed=seed,outer=outer,rule=k,threshold=t,n=len(idx),use_gaf=int(mask.sum())))
        assert (seen==1).all()
        for name,p in out.items():
            idn=dict(seed=seed,model=name)
            m,(s,t,precision,recall,f1,cm)=stats(y,p)
            m.update(fear_recall=recall[2],fear_f1=f1[2],disgust_f1=f1[1])
            if isprob(name):m.update(prob_stats(y,p))
            else:m.update(nll='',brier='',ece='')
            metrics.append(dict(**idn,**m))
            z=p.argmax(1)
            for i,label in enumerate(LABELS):
                classes.append(dict(**idn,label=label,n=s[i],pred=t[i],precision=precision[i],recall=recall[i],f1=f1[i]))
                confusions.append(dict(**idn,truth=label,**dict(zip(LABELS,cm[i]))))
            for i,source in enumerate(SOURCES):
                keep=d['source']==i
                sources.append(dict(**idn,source=source,n=keep.sum(),accuracy=(z[keep]==y[keep]).mean()))
            if isprob(name):
                pred=p.max(1);b=np.minimum((pred*15).astype(int),14)
                for i in range(15):
                    keep=b==i
                    if keep.any():reliability.append(dict(**idn,bin=i,n=keep.sum(),confidence=pred[keep].mean(),accuracy=(z[keep]==y[keep]).mean()))
            baseline='AF' if kind=='GPU' else name.split('_')[0]+'_AF'
            if name.startswith('Tuned_'):baseline='Tuned_AF'
            ref=out[baseline];a=ref.argmax(1)
            ok=a==y;hit=z==y;good=(~ok)&hit;bad=ok&(~hit)
            diff=loss(y,p)-loss(y,ref) if isprob(name) else None
            for i,j in [(1,1),(0,1),(1,0),(0,0)]:
                mask=(ok==i)&(hit==j)
                changes.append(dict(**idn,ref=baseline,ref_correct=i,new_correct=j,n=mask.sum(),
                                    changed=(mask&(a!=z)).sum(),d_nll=diff[mask].sum()/n if diff is not None else ''))
            if kind!='GPU':continue
            gap=margin(ref);bins=np.searchsorted(np.arange(1,11)/10,gap)
            for tag,mask in [('all',np.ones(n,bool)),('small',gap<=.5),('large',gap>.5)]+[('bin'+str(v+1),bins==v)for v in range(10)]:
                net=int((good&mask).sum()-(bad&mask).sum())
                assert net==int((hit&mask).sum()-(ok&mask).sum())
                bands.append(dict(**idn,ref=baseline,band=tag,n=mask.sum(),af_correct=(ok&mask).sum(),
                    route_gaf=(use[name]&mask).sum() if name in use else '',changed=((a!=z)&mask).sum(),
                    corrected=(good&mask).sum(),damaged=(bad&mask).sum(),net=net,
                    fear_n=(mask&(y==2)).sum(),fear_corrected=(good&mask&(y==2)).sum(),
                    fear_damaged=(bad&mask&(y==2)).sum(),d_nll=diff[mask].sum()/n))
                if tag=='large' and name in ['Margin50','Late2']:assert np.all(a[mask]==z[mask])
    means=[]
    for k in sorted(expected(kind)):
        subset=[r for r in metrics if r['model']==k]
        means.append(dict(model=k,**{u:float(np.mean([r[u]for r in subset])) if subset[0][u]!=''else '' for u in metrics[0] if u not in ['model','seed']}))
    for k,rows in dict(scores=metrics,means=means,by_class=classes,confusion=confusions,states=changes,
                       margin=bands,calibration=reliability,selection=choices,source_accuracy=sources,routing=usage).items():
        if rows:writecsv(folder/(k+'.csv'),rows)
    return means

def snapshot(c,complete=False):
    folder=Path(c['folder']);files=[]
    for s,k in jobs(c['kind']):
        p=folder/jobname(s,k)
        if p.with_suffix('.json').exists():files.extend([p.with_suffix('.json'),p.with_suffix('.npz')])
    if complete:
        assert len(files)==2*len(jobs(c['kind']))
        files.extend(sorted(folder.glob('*.csv')))
    output=folder.parent/('Course_'+c['kind']+('_Results.bin' if complete else '_Resume.bin'))
    tmp=output.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w') as z:
        record=dict(kind=c['kind'],key=c['key'],data_sha256=c['digest'],complete=complete,synthetic=c['small'],
                    labels=LABELS,sources=SOURCES,files={})
        for f in files:
            b=f.read_bytes();record['files'][f.name]=sha(b);z.writestr(f.name,b)
        z.writestr('receipt.json',json.dumps(record,indent=1))
    tmp.replace(output)
    return output

def restore(c,d,archive):
    folder=Path(c['folder'])
    with zipfile.ZipFile(archive)as z:
        assert len(z.namelist())==len(set(z.namelist()))
        r=json.loads(z.read('receipt.json'))
        assert r['key']==c['key'] and r['data_sha256']==c['digest'] and r['kind']==c['kind'] and r['synthetic']==c['small']
        for s,k in jobs(c['kind']):
            p=folder/jobname(s,k)
            if p.with_suffix('.json').name not in r['files']:continue
            raw,meta=[z.read(p.with_suffix(t).name)for t in ['.npz','.json']]
            for b,t in [(raw,'.npz'),(meta,'.json')]:assert sha(b)==r['files'][p.with_suffix(t).name]
            info=json.loads(meta);assert info['oof_sha256']==sha(raw)
            checkjob(d,c['kind'],s,k,arrays(io.BytesIO(raw)),info,c['key'])
            if p.with_suffix('.json').exists():
                readjob(folder,d,c['kind'],s,k,c['key'])
                assert sha(p.with_suffix('.npz').read_bytes())==sha(raw),'Conflicting checkpoints'
            else:
                p.with_suffix('.npz').write_bytes(raw);dump(p.with_suffix('.json'),info)

def setup(data,digest,work,kind,small=False,resume=None):
    assert kind in ('CPU','GPU') and file_sha(data)==digest,'Check input SHA-256'
    d=arrays(data);check(d,small)
    for fold in range(5):split(d,fold)
    versions=[np.__version__,platform.python_version()]
    if kind=='GPU':
        import torch
        versions.extend([str(torch.__version__),str(torch.version.cuda)])
        if not small:
            assert torch.cuda.device_count()==2,'Choose GPU T4 x2'
            for i in range(2):
                assert 'T4' in torch.cuda.get_device_name(i)
                print(i,torch.cuda.get_device_name(i))
    else:
        import sklearn,scipy
        versions.extend([sklearn.__version__,scipy.__version__])
    key=sha(json.dumps([file_sha(__file__),digest,kind,small,versions]).encode())
    folder=Path(work)/('cache_'+kind+'_'+key[:16]);folder.mkdir(parents=True,exist_ok=True)
    c=dict(kind=kind,digest=digest,data=str(data),folder=str(folder),key=key,small=small)
    if resume:restore(c,d,resume)
    for s,k in jobs(kind):
        if (folder/jobname(s,k)).with_suffix('.json').exists():readjob(folder,d,kind,s,k,key)
    dump(folder/'config.local',c)
    print('Validated rows, groups, folds:',len(d['y']),len(np.unique(d['group'])),np.bincount(d['fold']).tolist(),versions)
    print('Run key:',key,'completed:',len(list(folder.glob('s*_f*.json'))),'/',len(jobs(kind)))
    return c

def launch(c):
    import subprocess
    kind=c['kind'];folder=Path(c['folder'])
    total=jobs(kind);todo=[(s,k)for s,k in total if not (folder/(jobname(s,k)+'.json')).exists()]
    streams=[];start=time.monotonic();last=0;prev=len(total)-len(todo)
    if prev:snapshot(c)
    try:
        for slot in range(2):
            tasks=todo[slot::2]
            if not tasks:continue
            path=folder/('worker%d.log'%slot)
            with open(path,'w')as log:
                p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),str(folder/'config.local'),json.dumps(tasks)],
                    stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(slot)if kind=='GPU'else ''})
            streams.append((slot,p,path))
        while any(p.poll() is None for _,p,_ in streams):
            if any(p.poll() not in (None,0) for _,p,_ in streams):break
            count=len(list(folder.glob('s*_f*.json')))
            now=time.monotonic()
            if count>prev or now-last>=60:
                if count>prev:print('Snapshot:',snapshot(c).name,flush=True)
                prev=count;last=now
                print('%.1f min | %d/%d'%(float(now-start)/60,count,len(total)),[(i,path.read_text().splitlines()[-1:])for i,p,path in streams],flush=True)
            time.sleep(.2 if c['small']else 4)
        for slot,p,path in streams:
            if p.poll() not in (None,0):raise RuntimeError('Worker %s failed\n'%slot+path.read_text()[-1700:])
    finally:
        for slot,p,path in streams:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=8)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        if list(folder.glob('s*_f*.json')):print('Checkpoint',snapshot(c))
    assert len(list(folder.glob('s*_f*.json')))==len(total)

def finish(c):
    d=arrays(c['data']);check(d,c['small'])
    means=summarize(c,d)
    if c['kind']=='GPU':
        checkmeans=interval(c,d)
        for r in means:
            if r['model'] in checkmeans:assert abs(checkmeans[r['model']]-r['macro_f1'])<1e-10
    out=snapshot(c,True)
    with zipfile.ZipFile(out)as z:
        r=json.loads(z.read('receipt.json'))
        assert r['complete'] and all(sha(z.read(name))==h for name,h in r['files'].items())
    print('Model                   Macro-F1(%)     UAR(%)     Acc(%)')
    for r in means:print('%-23s %9.3f %10.3f %10.3f'%(r['model'],100*r['macro_f1'],100*r['uar'],100*r['accuracy']))
    print('Download privately:',out,'SHA-256',file_sha(out))
    return out
def interval(c,d):
    """Equal-probability group draws inside each fold, common to all arms and seeds."""
    from scipy.sparse import csr_matrix
    folder=Path(c['folder'])
    arms=['Margin','GAF','AF','Late2','Late','Confidence','Direct','WideAF','Margin50','Margin80']
    pairs=[('Margin',x) for x in ('GAF','AF','Late2','Late','Confidence','Direct')]+[('GAF','AF'),('GAF','WideAF'),('Direct','GAF'),('Margin50','GAF'),('Margin80','GAF')]
    n=len(d['y']);K=len(arms);g=d['group'];G=len(np.unique(g))
    assert set(g)==set(range(G))
    blocks=[np.unique(g[d['fold']==i])for i in range(5)]
    cols=[];random=[]
    for ii,s in enumerate(SEEDS):
        pred=np.empty((n,K),np.int32);z0=np.empty(n,bool)
        for outer in range(5):
            a,r=readjob(folder,d,'GPU',s,outer,c['key']);ix=a['rows']
            pred[ix]=np.column_stack([a[k].argmax(1)for k in arms])
            z0[ix]=margin(a['AF'])<=r['selection']['Margin']['selected']
            # A uniform switch in each held-out fold has an exact expected change in correct count.
            yy=d['y'][ix];v=(pred[ix,1]==yy).astype(int)-(pred[ix,2]==yy)
            random.append(dict(seed=s,fold=outer,n=len(ix),routed=int(z0[ix].sum()),
                observed_net=int(v[z0[ix]].sum()),expected_random_net=float(v.sum()*z0[ix].mean())))
        cols.append(49*(np.arange(K)+ii*K)+7*d['y'][:,None]+pred)
    cells=np.hstack(cols)
    h=csr_matrix((np.ones(cells.size),(np.repeat(g,cells.shape[1]),cells.ravel())),
                 shape=(G,49*len(SEEDS)*K)).T.tocsr()
    def f1(w):
        m=(h@w.T).T.reshape(len(w),len(SEEDS),K,7,7)
        tp=np.diagonal(m,axis1=-2,axis2=-1)
        return (2*tp/np.maximum(m.sum(-1)+m.sum(-2),1)).mean(axis=(1,3))
    obs=f1(np.ones((1,G)))[0]
    rng=np.random.default_rng(42);out=[];B=100 if c['small']else 10000
    for _ in range(B//100):
        w=np.zeros((100,G))
        for z in blocks:
            size=len(z)
            j=rng.integers(size,size=(100,size))+np.arange(100)[:,None]*size
            w[:,z]=np.bincount(j.ravel(),minlength=100*size).reshape(100,size)
        out.append(f1(w))
    empirical=np.vstack(out)
    rows=[]
    for left,right in pairs:
        l,r=arms.index(left),arms.index(right)
        lo,hi=np.quantile(100*(empirical[:,l]-empirical[:,r]),[.025,.975])
        rows.append(dict(candidate=left,baseline=right,delta_macro_f1_pp=(obs[l]-obs[r])*100,
                         lower_pp=lo,upper_pp=hi,replicates=B))
    writecsv(folder/'bootstrap.csv',rows);writecsv(folder/'random_control.csv',random)
    return dict(zip(arms,obs))

def probe(kind,dev):
    # Only fabricated data. This never accesses course features or the real run folder.
    rng=np.random.default_rng(136)
    n=140
    d=dict(y=np.tile(np.arange(7),20),source=np.arange(n)%3,group=np.arange(n)//2,fold=np.arange(n)//28)
    for k,t in zip('fag',[3,8,8]):
        d[k]=rng.normal(size=(n,t,9)).astype('f');d[k+'m']=np.ones((n,t),bool)
        d[k+'t']=rng.random((n,t)).astype('f')
    d['f'][::19]=0;d['fm'][::19]=False;check(d,True)
    if kind=='GPU':
        import torch
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        if dev!='cpu':
            assert torch.cuda.device_count()==1
            assert 'T4' in torch.cuda.get_device_name(0)
        obj=Neural(d,dev,True)
        req={k:[LRATES[0]]for k in HEADS}
        a,_=obj.phase(*split(d,0)[:2],42,req)
        assert len(a)==9
    else:
        fit,val,_,_=split(d,0)
        pools={k:pooled(d,k)for k in 'gaf'}
        x,q=linear_data(pools,'GAF',fit,val)
        for k in GRID:linear_fit(k,GRID[k][0],d['y'][fit],x,q)
    print('Synthetic OK',kind,dev)

def preflight(c):
    import subprocess
    kind=c['kind']
    devices=['0','1']if kind=='GPU'else ['']
    dev='cuda:0' if kind=='GPU' and not c['small'] else 'cpu'
    ps=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'probe',kind,dev],stdout=subprocess.PIPE,
         stderr=subprocess.STDOUT,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':s})for s in devices]
    results=[(p,p.communicate()[0])for p in ps]
    for slot,(p,log) in enumerate(results):
        if p.returncode:raise RuntimeError('Preflight failed: '+log[-1600:])
        print('worker',slot,log.splitlines()[-1])
    return c['key']

if __name__=='__main__':
    if sys.argv[1]=='probe':probe(sys.argv[2],sys.argv[3])
    else:worker(sys.argv[1],json.loads(sys.argv[2]))
