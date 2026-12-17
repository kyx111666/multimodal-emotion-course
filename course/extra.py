from test import mock,e,np,Path,tempfile
import torch,json
torch.set_num_threads(1)
d=mock();out=e.split(d,0)[3]
with tempfile.TemporaryDirectory()as td:
 for kind in ['GPU','CPU']:
    records=[]
    for modify in [0,1]:
        v={k:a.copy() for k,a in d.items()}
        if modify:v['y'][out]=(v['y'][out]+2)%7
        log=Path(td)/'tmp.json'
        if kind=='GPU':result=e.Neural(v,'cpu',True).run(0,17,log,{})
        else:result=e.classic(v,{k:e.pooled(v,k)for k in 'gaf'},0,log,{})
        records.append((json.loads(log.read_text())['selection'],result))
    assert records[0][0]==records[1][0]
    for k,a in records[0][1].items():np.testing.assert_array_equal(a,records[1][1][k])
    print('PASS outer-label intervention',kind,len(records[0][1]))
for k,h in [('f',512),('a',768),('g',384)]:
 d[k]=np.repeat(d[k][:,:,:1],h,axis=2)
obj=e.Neural(d,'cpu',False)
counts={};start={}
for arm in e.HEADS[:-1]:
 model,fn=obj.network(arm,42)
 counts[arm]=sum(x.numel() for x in model.parameters())
 with torch.no_grad():start[arm]=fn(torch.arange(10))
assert counts['GAF']-counts['WideAF']==24
torch.testing.assert_close(start['AF'],start['WideAF'],rtol=1e-4,atol=1e-5)
obj.epochs=1
res,logs=obj.phase(*e.split(d,0)[:2],42,{k:[.001]for k in e.HEADS})
print('PASS full widths',counts,logs[-1]['params'])
a=np.zeros((3,7));a[:,:2]=[[.75,.25],[.755,.245],[.7,.3]]
g=np.zeros_like(a);g[:,1]=1
h=dict(AF=a,GAF=g,G=g)
l=e.combine('Late',2,h)
assert l[0,0]==l[0,1] and l[1,0]>l[1,1] and l[2,0]<l[2,1]
assert (e.combine('Margin',.5,h).argmax(1)==[1,0,1]).all()
print('PASS boundary m=0.50, 0.51, 0.40')
