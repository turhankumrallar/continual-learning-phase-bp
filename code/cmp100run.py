import sys,os,ctypes,time,json,random,importlib
from pathlib import Path
out=Path(__file__).resolve().parent
method=sys.argv[1]
seed=int(sys.argv[2])
assert method in ('bp','cbp')
out=out/'runs'/str(seed)
out.mkdir(parents=True,exist_ok=True)
sys.stdout=sys.stderr=open(out/(method+'.log'),'x',buffering=1)
print(time.ctime(),method)
if os.name=="nt": ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root))
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
oe=importlib.import_module('lop.permuted_mnist.online_expr')
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
cfg='bp/std_net.json' if method=='bp' else 'cbp.json'
p=json.loads((root/'lop/permuted_mnist/cfg'/cfg).read_text())
p.update(num_tasks=100,num_features=100,mini_batch_size=1,step_size=.003,use_gpu=int("--gpu" in sys.argv),replacement_rate=.0001,data_file=str(out/(method+'.pkl')))
print(p)
task=0
start=time.perf_counter()
def progress(it):
    global task
    task+=1
    for i,v in enumerate(it,1):
        yield v
        if i%5000==0: print(time.ctime(),task,i,round(time.perf_counter()-start,2))
oe.tqdm=progress
oe.online_expr(p)
print('Done',time.ctime())
