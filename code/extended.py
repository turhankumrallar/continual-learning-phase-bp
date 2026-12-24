from pilot import *
import ctypes,inspect
def keep_awake():
    return ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

def save_checkpoint(folder,mode,model,task):
    state={'task':task,'net':model.net.state_dict(),'torch':torch.get_rng_state()}
    if hasattr(model,'gnt'):
        state['gnt']={k:getattr(model.gnt,k) for k in ('ages','util','bias_corrected_util','mean_feature_act','accumulated_num_features_to_replace')}
    if mode not in ('BP','CBP'):
        state['spectra']=inspect.getclosurevars(inspect.unwrap(model.opt.step)).nonlocals['states']
    tmp=folder/(mode+'.partial')
    torch.save(state,tmp)
    tmp.replace(folder/(mode+'.pt'))

def continue_run(d):
    keep_awake()
    folder,mode,model,task=[d[k] for k in ('folder','mode','model','task')]
    save_checkpoint(folder,mode,model,task)
    print('Continuing to 100',task,flush=True)
    run(**{k:d[k] for k in inspect.signature(run).parameters})

def run(folder,mode,model,task,x,y,rng,pixels,data_order,log,start,records,partial=None):
    while task<100:
        task+=1
        if partial is None:
            pixels=pixels[rng.permutation(784)]
            data_order=data_order[rng.permutation(60000)]
        hits=np.empty(60000,dtype=np.uint8)
        labels=torch.from_numpy(y[data_order].astype('int64'))
        offset=0
        if partial is not None:
            offset=len(partial)
            hits[:offset]=partial.numpy()
            partial=None
        for k in range(offset,60000,1000):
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
            for retry in range(6):
                try:
                    temp.replace(folder/(mode+'.js'))
                    break
                except PermissionError:
                    time.sleep(.1)
        np.save(folder/f'{mode}-{task}.npy',hits)
        save_checkpoint(folder,mode,model,task)
    print('Done 100',flush=True)

def launch(mode,seed):
    keep_awake()
    folder=here/str(seed)
    folder.mkdir(exist_ok=True)
    raw=ref/'data/MNIST/raw'
    x=np.memmap(raw/'train-images-idx3-ubyte',dtype='uint8',mode='r',offset=16,shape=(60000,784))
    y=np.memmap(raw/'train-labels-idx1-ubyte',dtype='uint8',mode='r',offset=8,shape=(60000,))
    rng=np.random.RandomState(seed)
    data_order=np.random.RandomState(123).permutation(60000)
    pixels=np.arange(784)
    model=build(mode,seed)
    task=0
    cp=folder/(mode+'.pt')
    partial=None
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        task=state['task']
        partial=state.get('hits')
        model.net.load_state_dict(state['net'])
        torch.set_rng_state(state['torch'])
        for key,value in state.get('gnt',{}).items():
            setattr(model.gnt,key,value)
        if 'spectra' in state:
            inspect.getclosurevars(inspect.unwrap(model.opt.step)).nonlocals['states'][:]=state['spectra']
        for _ in range(task):
            pixels=pixels[rng.permutation(784)]
            data_order=data_order[rng.permutation(60000)]
    csv=folder/(mode+'.csv')
    records=[]
    elapsed=0
    if task:
        count=task*60 if partial is None else (task-1)*60+len(partial)//1000
        lines=csv.read_text().splitlines()[:count+1]
        assert len(lines)==count+1
        for row in lines[1:]:
            a,b,c,v,sec=row.split(',')
            records.append([int(a),int(b),round(float(v),5)])
            elapsed=float(sec)
        csv.write_text(chr(10).join(lines)+chr(10))
    log=csv.open('a' if task else 'x',buffering=1)
    if not task:print('task,examples,correct,accuracy,seconds',file=log)
    start=time.monotonic()-elapsed
    print('Resuming',mode,seed,task,len(partial) if partial is not None else 0,flush=True)
    if partial is not None:
        assert int(partial.sum())==int(lines[-1].split(',')[2])
        task-=1
    run(folder,mode,model,task,x,y,rng,pixels,data_order,log,start,records,partial)

if __name__=='__main__':
    launch(sys.argv[1],int(sys.argv[2]))

