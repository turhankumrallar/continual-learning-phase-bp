"""Permuted MNIST PCA-CBP pilot. Run beside the office cmp100 folders."""
import os, sys, time, json, random, csv, pickletools, ctypes
from pathlib import Path
base = Path(__file__).resolve().parent
seed = int(sys.argv[1])
threads = int(sys.argv[2])
out = base / f'seed{seed}'
out.mkdir(exist_ok=True)
smoke = '--smoke' in sys.argv
if not smoke:
    sys.stdout = sys.stderr = open(out/'pilot.log', 'x', buffering=1)
    if os.name=="nt": ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
root = base
os.chdir(root)
sys.path.insert(0, str(root))
import test1 as t
import lop.permuted_mnist.online_expr as oe
from lop.algos.gnt import GnT
torch, np = t.torch, t.np
torch.set_num_threads(threads)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
rng = torch.Generator().manual_seed(seed*1000+64)
print('seed', seed, 'threads', threads, flush=True)
params = json.loads(Path('lop/permuted_mnist/cfg/cbp.json').read_text())
params.update(num_tasks=2 if smoke else 10, num_features=100, mini_batch_size=1,
              step_size=.003, use_gpu=0, replacement_rate=.0001,
              data_file=str(out/('smoke.pkl' if smoke else 'pilot.pkl')))
print(time.ctime(), params, flush=True)
# Compare the unmodified warm-up predictions with the previous seed 42 run.
suffix = {42:'231033',43:'seed43',44:'seed44',45:'seed45-gpu'}[seed]
with (base/'runs'/str(seed)/'cbp.pkl').open('rb') as f:
    assert b'accuracies' in f.read(100)
    f.seek(0)
    for _, raw, _ in pickletools.genops(f):
        if isinstance(raw, bytes) and len(raw) >= 24000000:
            baseline = np.frombuffer(raw[-24000000:], dtype='<f4').reshape(100,60000)
            break

original_generate = GnT.gen_new_features
@torch.no_grad()
def generate(self, features_to_replace, num_features_to_replace):
    global resets
    # Keep the reference RNG draws, outgoing resets, ages and bias corrections.
    original_generate(self, features_to_replace, num_features_to_replace)
    n = int(num_features_to_replace[0])
    if not n or basis is None:
        return
    indices = features_to_replace[0]
    ids = torch.randint(64, (n,), generator=rng)
    signs = 2*torch.randint(2, (n,1), generator=rng)-1
    scale = self.bounds[0]*(784/3)**0.5
    self.net[0].weight[indices] = signs*basis[ids]*scale
    if smoke:
        assert torch.allclose(self.net[0].weight[indices].norm(dim=1),torch.full((n,),scale))
        # Layer 2 regenerates its own rows after the layer 1 reset.
        unchanged = torch.ones(100,dtype=torch.bool)
        unchanged[features_to_replace[1]] = False
        assert not self.net[2].weight[unchanged][:,indices].count_nonzero()
    resets += n

original_learn = oe.ContinualBackprop.learn
def learn(self,x,target):
    global basis, pca_seconds
    loss, logits = original_learn(self,x,target)
    if not torch.isfinite(loss):
        raise ArithmeticError('non-finite loss')
    hits.append(int(logits.argmax(1).eq(target).item()))
    if len(hits) <= 2000:
        buffer[len(hits)-1].copy_(x[0])
        if len(hits)==2000:
            if task==1 and seed==42 and threads==1:
                assert np.array_equal(hits,baseline[0,:2000]), 'baseline mismatch'
            start = time.perf_counter()
            z = buffer.double()
            z -= z.mean(0)
            _, vectors = torch.linalg.eigh(z.T @ z / 1999)
            basis = vectors[:,-64:].T.contiguous().float()
            assert torch.isfinite(basis).all()
            pca_seconds = time.perf_counter()-start
            print(time.ctime(),task,'PCA ready',pca_seconds,flush=True)
    return loss, logits

task = 0
buffer = torch.empty(2000,784)
order = np.random.RandomState(seed)
def progress(it):
    global task, basis, hits, resets, pca_seconds
    task += 1
    basis, hits, resets = None, [], 0
    order.permutation(784)
    order.permutation(60000)
    state = np.random.get_state()
    expected = order.get_state()
    assert np.array_equal(state[1],expected[1]) and state[2]==expected[2]
    for i,v in enumerate(it,1):
        yield v
        if i==2500 or i%5000==0:
            print(time.ctime(),task,i,'PCA resets',resets,'accuracy',sum(hits)/i,flush=True)
        if smoke and i==2500:
            break
    assert resets>0 and len(hits)==(2500 if smoke else 60000)
    if not smoke:
        for lo,hi in [(0,100),(100,1000),(1000,2000),(2000,5000),(5000,15000),(15000,60000),(0,60000)]:
            writer.writerow([task,lo+1,hi,100*np.mean(hits[lo:hi]),
                             100*baseline[task-1,lo:hi].mean(dtype=float),resets,pca_seconds])
        report.flush()

GnT.gen_new_features = generate
oe.ContinualBackprop.learn = learn
oe.tqdm = progress
if not smoke:
    report = open(out/'comparison.csv','x',newline='')
    writer = csv.writer(report)
    writer.writerow(['task','first','last','pca_cbp_pct','cbp_pct','task_pca_resets','pca_seconds'])
oe.online_expr(params)
assert task==params['num_tasks']
print('Done',time.ctime(),flush=True)
