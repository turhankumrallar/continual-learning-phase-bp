"""Online permuted MNIST, one FFT per neuron's incoming weight vector."""
import sys,os,time,json,math,random
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(1)
here=Path(__file__).resolve().parent
ref=here
sys.path.insert(0,str(ref))
from lop.nets.deep_ffnn import DeepFFNN
from lop.algos.bp import Backprop
from lop.algos.cbp import ContinualBackprop
methods=['BP','CBP','FFT-BP','FFT-CBP','Phase-BP','Amplitude-BP']
lr=.003
def fft(x): return torch.fft.rfft(x,norm='ortho')
def inv(x): return torch.fft.irfft(x,norm='ortho')
def state(w,mode):
    z=fft(w.detach())
    if mode.startswith('FFT'):
        u=torch.linspace(0,1,z.shape[-1],device=w.device)
        return torch.where(u<1/3,.5,torch.where(u>2/3,1.5,1.))
    return [z,z.abs(),torch.sgn(z)]
@torch.no_grad()
def update(w,g,s,mode):
    G=fft(g)
    if mode.startswith('FFT'):
        # IFFT(FFT(W) - lr*H*FFT(g)) by linearity, avoiding W roundoff.
        w.add_(inv(s*G),alpha=-lr)
        return
    z,mag,unit=s
    if mode=='Phase-BP':
        # Project the unconstrained spectral step onto fixed magnitudes.
        # DC and Nyquist are real and keep their initial signs.
        z.add_(G,alpha=-lr)
        z.copy_(torch.sgn(z)*mag)
        z[:,::z.size(1)-1]=unit[:,::z.size(1)-1]*mag[:,::z.size(1)-1]
    else:
        mag.add_((unit.conj()*G).real,alpha=-lr).clamp_min_(0)
        z.copy_(mag*unit)
    w.copy_(inv(z))

def build(mode,seed,device):
    random.seed(seed);torch.manual_seed(seed)
    net=DeepFFNN(input_size=784,num_features=2000,num_outputs=10,num_hidden_layers=3).to(device)
    if mode.endswith('CBP'):
        model=ContinualBackprop(net,step_size=lr,loss='nll',device=device,replacement_rate=1e-6,
              decay_rate=.99,maturity_threshold=100,util_type='adaptable_contribution',accumulate=True)
    else:
        model=Backprop(net,step_size=lr,loss='nll')
    if mode not in ('BP','CBP'):
        layers=list(net.layers)[::2]
        assert len(layers)==4
        states=[state(layer.weight,mode) for layer in layers]
        @torch.no_grad()
        def step():
            for layer,s in zip(layers,states):
                update(layer.weight,layer.weight.grad,s,mode)
                layer.bias.add_(layer.bias.grad,alpha=-lr)
        model.opt.step=step
        model.spectra=states

    return model

import gzip,csv,statistics,argparse
def dataset():
    def read(name,n):
        raw=gzip.decompress((here/'data'/name).read_bytes())
        return torch.from_numpy(np.frombuffer(raw,dtype=np.uint8,offset=n).copy())
    x=read('train-images-idx3-ubyte.gz',16).reshape(60000,784)
    y=read('train-labels-idx1-ubyte.gz',8).long()
    return x,y

def order(seed):
    rng=np.random.RandomState(seed)
    rows=np.arange(60000)
    cols=np.arange(784)
    for task in range(1,int(os.environ.get("TASK_LIMIT","800"))+1):
        cols=cols[rng.permutation(784)]
        rows=rows[rng.permutation(60000)]
        yield task,rows,cols

def batch(x,y,rows,cols,device):
    return x[torch.from_numpy(rows)].to(device).index_select(1,torch.tensor(cols,device=device)).float().div_(255),y[torch.from_numpy(rows)].to(device)

@torch.no_grad()
def metrics(model,x):
    _,h=model.net.predict(x[:2000])
    dead=[(v.abs().sum(0)==0).float().mean().item()*100 for v in h]
    ranks=[]
    for v in h:
        sv=torch.linalg.svdvals(v.cpu())
        p=sv/sv.sum().clamp_min(1e-30)
        ranks.append(float((-torch.special.xlogy(p,p).sum()).exp())/20)
    w=[l.weight.abs() for l in list(model.net.layers)[::2]]
    return [sum(dead)/3,sum(ranks)/3,sum(v.sum().item() for v in w)/sum(v.numel() for v in w)]

def sync(device):
    if device.startswith('cuda'):torch.cuda.synchronize()

def bench(device,count):
    x,y=dataset()
    _,r,c=next(order(42))
    x,y=batch(x,y,r[:count+110],c,device)
    for mode in methods:
        model=build(mode,42,device)
        assert sum(p.numel() for p in model.net.parameters())==9594010
        for i in range(110+count):
            if i==110:
                sync(device)
                t=time.monotonic()
            loss,out=model.learn(x[i:i+1],y[i:i+1])
        sync(device)
        seconds=time.monotonic()-t
        assert torch.isfinite(loss)
        print(mode,round(count/seconds,2),'examples/s',round(seconds/count*48000000/3600,1),'hours/run',flush=True)
        del model
        import gc
        gc.collect()

def save(model,task,path,rows):
    state=dict(task=task,net=model.net.state_dict(),rng=torch.get_rng_state(),rows=rows)
    if hasattr(model,'spectra'):state['spec']=model.spectra
    if hasattr(model,'gnt'):
        state['gnt']={k:getattr(model.gnt,k) for k in ('util','ages','bias_corrected_util','mean_feature_act','accumulated_num_features_to_replace')}
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)

def restore(model,path,device):
    if not path.exists():return 0,[]
    state=torch.load(path,map_location=device,weights_only=True)
    model.net.load_state_dict(state['net'])
    if 'spec' in state:model.spectra[:]=state['spec']
    for k,v in state.get('gnt',{}).items():setattr(model.gnt,k,v)
    torch.set_rng_state(state['rng'].cpu())
    return state['task'],state['rows']

def publish(folder,results):
    tmp=folder/'tasks.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['task','accuracy_pct','dead_pct_before','effective_rank_pct_before','mean_abs_weight_before','seconds'])
        w.writerows(results)
    tmp.replace(folder/'tasks.csv')

def run(mode,seed,device,root):
    folder=root/str(seed)/mode
    folder.mkdir(exist_ok=True,parents=True)
    checkpoint=folder/'last.pt'
    model=build(mode,seed,device)
    last,results=restore(model,checkpoint,device)
    publish(folder,results)
    print('START',mode,seed,device,'after',last,flush=True)
    x,y=dataset()
    for task,r,c in order(seed):
        if task<=last:continue
        start=time.monotonic()
        a,b=batch(x,y,r,c,device)
        stats=metrics(model,a)
        print('TASK',task,'metrics',stats,flush=True)
        score=torch.zeros((),device=device,dtype=torch.int64)
        for i in range(60000):
            loss,out=model.learn(a[i:i+1],b[i:i+1])
            score+=out.argmax(1).eq(b[i:i+1]).sum()
            if (i+1)%1000==0:
                if not torch.isfinite(loss):raise ArithmeticError('Nonfinite loss')
                print(task,i+1,score.item(),round(time.monotonic()-start,2),flush=True)
        results.append([task,score.item()/600,*stats,time.monotonic()-start])
        save(model,task,checkpoint,results)
        publish(folder,results)
    if len(results)==800: (folder/'done').write_text('800')
    print('DONE',mode,seed,flush=True)

jobs=[(m,s) for s in range(42,72) for m in ['Phase-BP','CBP','BP','FFT-CBP','FFT-BP','Amplitude-BP']]
def guarded(job,device,root):
    import msvcrt,ctypes
    mode,seed=jobs[job]
    folder=root/str(seed)/mode
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'worker.lock').open('a+b') as lock:
        while True:
            if (folder/'done').exists():return
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:time.sleep(30)
        if (folder/'done').exists():return
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        if device=='cpu':torch.set_num_threads(4)
        run(mode,seed,device,root)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--bench',type=int)
    parser.add_argument('--job',type=int,choices=range(180))
    parser.add_argument('--root',type=Path,default=here/'results')
    args=parser.parse_args()
    if args.bench:bench(args.device,args.bench)
    elif args.job is not None:guarded(args.job,args.device,args.root)
    else:parser.error('choose --bench N or --job ID')

