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
        u=torch.linspace(0,1,z.shape[-1])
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

def build(mode,seed):
    random.seed(seed);torch.manual_seed(seed)
    net=DeepFFNN(input_size=784,num_features=100,num_outputs=10,num_hidden_layers=3)
    if mode.endswith('CBP'):
        model=ContinualBackprop(net,step_size=lr,loss='nll',replacement_rate=.0001,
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
    return model

def check():
    for n in [784,100]:
        w=torch.randn(10,n,dtype=torch.float64)
        g=torch.randn_like(w)
        v=w.clone()
        update(v,g,1.,'FFT-BP')
        torch.testing.assert_close(v,w-lr*g)
        for mode in methods[2:]:
            v=w.clone()
            st=state(v,mode)
            update(v,g,st,mode)
            if mode.startswith('FFT'):
                torch.testing.assert_close(v,inv(fft(w)-lr*st*fft(g)))
            elif mode=='Phase-BP':
                torch.testing.assert_close(fft(w).abs(),fft(v).abs())
            else:
                assert (fft(v)*fft(w).conj()).imag.abs().max()<1e-10
            assert (g*(v-w)).sum()<0
    x=torch.rand(1,784)
    for mode in methods:
        model=build(mode,42)
        for i in range(250):
            loss,out=model.learn(x,torch.tensor([i%10]))
            if i==0:
                if mode=='BP': initial=out
                torch.testing.assert_close(out,initial)
            assert torch.isfinite(loss)
        print(mode,'OK',flush=True)

def train(mode,seed):
    folder=here/str(seed)
    folder.mkdir(exist_ok=True)
    log=(folder/(mode+'.csv')).open('x',buffering=1)
    print('task,examples,correct,accuracy,seconds',file=log)
    raw=ref/'data/MNIST/raw'
    x=np.memmap(raw/'train-images-idx3-ubyte',dtype='uint8',mode='r',offset=16,shape=(60000,784))
    y=np.memmap(raw/'train-labels-idx1-ubyte',dtype='uint8',mode='r',offset=8,shape=(60000,))
    rng=np.random.RandomState(seed)
    data_order=np.random.RandomState(123).permutation(60000)
    pixels=np.arange(784)
    model=build(mode,seed)
    start=time.monotonic()
    records=[]
    for task in range(1,101):
        pixels=pixels[rng.permutation(784)]
        data_order=data_order[rng.permutation(60000)]
        hits=np.empty(60000,dtype=np.uint8)
        labels=torch.from_numpy(y[data_order].astype('int64'))
        for k in range(0,60000,1000):
            block=torch.from_numpy(x[data_order[k:k+1000,None],pixels]).float().div_(255)
            for i in range(1000):
                j=k+i
                loss,out=model.learn(block[i:i+1],labels[j:j+1])
                if not math.isfinite(loss.item()): raise ValueError((mode,task,j))
                hits[j]=out.argmax().item()==labels[j].item()
            total=int(hits[:k+1000].sum())
            acc=total*100/(k+1000)
            elapsed=time.monotonic()-start
            print(f'{task},{k+1000},{total},{acc:.6f},{elapsed:.1f}',file=log)
            if k==0 or (k+1000)%10000==0: print(task,k+1000,acc,elapsed,flush=True)
            records.append([task,k+1000,round(acc,5)])
            temp=folder/(mode+'.tmp')
            temp.write_text('window.data['+json.dumps(mode)+']='+json.dumps(records)+';')
            temp.replace(folder/(mode+'.js'))
        np.save(folder/f'{mode}-{task}.npy',hits)
    print('Done',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test': check()
    else:
        assert sys.argv[1] in methods
        train(sys.argv[1],int(sys.argv[2]))
