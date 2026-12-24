"""Run only the authors' reference experiment, with the reduced settings used here."""
from pathlib import Path
import os, sys, gzip, shutil, random, json, pickle
sys.dont_write_bytecode=True
os.environ["OMP_NUM_THREADS"]="1"
import torch, torchvision, numpy as np
from lop.permuted_mnist.load_mnist import mnist
from lop.permuted_mnist.online_expr import online_expr
from torchvision.datasets.utils import check_integrity
root=Path(__file__).resolve().parent
os.chdir(root)
torch.set_num_threads(1)
def main():
    raw=root/"data"/"MNIST"/"raw"
    torchvision.datasets.MNIST(root="data",train=True,download=True)
    for name,digest in torchvision.datasets.MNIST.resources:
        if name.startswith("train-"):
            shutil.copyfile(raw/name,root/"data"/name)
        archive=raw/name
        if not check_integrity(str(archive),digest):
            raise RuntimeError(f"Missing or invalid MNIST file: {name}")
        with gzip.open(archive,"rb") as f, archive.with_suffix("").open("wb") as out:
            shutil.copyfileobj(f,out)
    torch.manual_seed(42)
    mnist()
    print("MNIST ready. Seed 42. CPU.",flush=True)
    if "--prepare" in sys.argv:return
    for method,config in [("bp","bp/std_net.json"),("cbp","cbp.json")]:
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        params=json.loads((root/"lop/permuted_mnist/cfg"/config).read_text())
        params.update(num_tasks=2,num_features=100,mini_batch_size=1,step_size=0.003,use_gpu=0,replacement_rate=0.0001,data_file=f"data/{method}.pkl")
        print(method,flush=True)
        online_expr(params)
        with open(params["data_file"],"rb") as handle:
            acc=pickle.load(handle)["accuracies"].reshape(2,60000)
        for task,correct in enumerate(acc.sum(1).tolist(),1):
            print(f"{method} task {task}: {int(correct)}/60000 ({correct/600:.2f}%)",flush=True)
if __name__=="__main__":main()
