from experiment import build, dataset, order, batch, torch
import statistics as st, time, json
from pathlib import Path
dev='cuda'
seed=42
print(torch.__version__,torch.cuda.get_device_name(),flush=True)
_,r,c=next(order(seed))
x,y=batch(*dataset(),r[:2500],c,dev)
main=build('BP',seed,dev)
initial=[p.detach().clone() for p in main.net.parameters()]
assert sum(p.numel() for p in initial)==9594010

def reset(m,total):
    with torch.no_grad():
        for p,u in zip(m.net.parameters(),initial):
            p.copy_(u)
        total.zero_()
    torch.cuda.synchronize()

def step(m,a,b,total):
    loss,out=m.learn(a,b)
    total+=out.argmax(1).eq(b).sum()
    return loss,out

def prepare(k):
    m=build('BP',seed,dev)
    hits=torch.zeros((),device=dev,dtype=torch.int64)
    sx=x[:k].clone()
    sy=y[:k].clone()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(50):
            step(m,x[j:j+1],y[j:j+1],hits)
    torch.cuda.current_stream().wait_stream(stream)
    reset(m,hits)
    t=time.perf_counter()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for j in range(k):
            loss,out=step(m,sx[j:j+1],sy[j:j+1],hits)
    graph.replay()
    torch.cuda.synchronize()
    print('Captured',k,round(time.perf_counter()-t,3),flush=True)
    reset(m,hits)
    return m,hits,graph,sx,sy,loss,out

score=torch.zeros((),device=dev,dtype=torch.int64)
for i in range(100):
    step(main,x[i:i+1],y[i:i+1],score)
variants={0:(main,score),1:prepare(1),20:prepare(20)}

def test(k,n):
    m,hits,*args=variants[k]
    reset(m,hits)
    if k:graph,sx,sy,loss,out=args
    checks=[]
    t=time.perf_counter()
    for i in range(0,n,k or 1):
        if k:
            sx.copy_(x[i:i+k])
            sy.copy_(y[i:i+k])
            graph.replay()
        else:
            loss,out=step(m,x[i:i+1],y[i:i+1],hits)
        if (i+(k or 1))%1000==0:
            assert torch.isfinite(loss)
            checks.append(hits.item())
    torch.cuda.synchronize()
    sec=time.perf_counter()-t
    return sec,checks,loss.item()

def compare():
    a,b=variants[0][:2]
    for k in (1,20):
        m,hits=variants[k][:2]
        delta=max((p-q).abs().max().item() for p,q in zip(a.net.parameters(),m.net.parameters()))
        print('max_abs_diff',k,delta,flush=True)
        assert hits.item()==b.item() and delta<1e-6
for k in variants:test(k,200)
compare()
n=2000
records={k:[] for k in variants}
for indices in [(0,1,20),(20,1,0),(1,0,20),(20,0,1)]:
    ref=None
    for k in indices:
        sec,counts,loss=test(k,n)
        print(k,round(sec,4),round(n/sec,1),counts,loss,flush=True)
        records[k].append(sec)
        if ref is None:ref=counts
        assert ref==counts
    compare()
print('median examples/sec',{k:round(n/st.median(v),2) for k,v in records.items()},flush=True)
Path('bench_cuda42.json').write_text(json.dumps(dict(samples=n,times=records)))

