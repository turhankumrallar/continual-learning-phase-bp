"""Prepare the raw and shuffled MNIST files used by the experiment scripts."""
from pathlib import Path
import os, sys, gzip, shutil
sys.dont_write_bytecode=True
os.environ["OMP_NUM_THREADS"]="1"
import torch, torchvision
from lop.permuted_mnist.load_mnist import mnist
from torchvision.datasets.utils import check_integrity
root=Path(__file__).resolve().parent
os.chdir(root)
torch.set_num_threads(1)
def main():
    raw=root/"data"/"MNIST"/"raw"
    torchvision.datasets.MNIST(root="data",train=True,download=True)
    for name,digest in torchvision.datasets.MNIST.resources:
        archive=raw/name
        if not check_integrity(str(archive),digest):
            raise RuntimeError(f"Missing or invalid MNIST file: {name}")
        if name.startswith("train-"):
            shutil.copyfile(archive, root/"data"/name)
        with gzip.open(archive,"rb") as f, archive.with_suffix("").open("wb") as out:
            shutil.copyfileobj(f,out)
    torch.manual_seed(42)
    mnist()
    print("MNIST ready. Seed 42. CPU.",flush=True)

if __name__ == "__main__":
    main()
