"""Recompute the tables and both plots from saved task records. No training."""
from pathlib import Path
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(Path(__file__).resolve().parent)
D=Path("data")
out=Path("output")
out.mkdir(exist_ok=True)
ref=np.loadtxt(D/"reference.txt",usecols=range(2,102)).reshape(4,2,100)/600
paper=np.loadtxt(D/"fig3b_est.csv")
pca=np.array([[float(x.replace(",", ".")) for x in row[2:]] for row in list(csv.reader(open(D/"pca.csv",encoding="utf-8-sig"),delimiter=";"))[1:]]).reshape(4,10,3)
assert np.allclose(pca[:,:,:2],ref[:,:,:10].transpose(0,2,1))
def stats(x):
    return np.round([x.mean(),x.std(ddof=1)],4)
for group in (ref[:,0],ref[:,1],ref[:,1]-ref[:,0]):
    early,late=group[:,:10].mean(1),group[:,-10:].mean(1)
    print(stats(early),stats(late),stats(late-early),late)
print("PCA",pca.mean((0,1)),stats((pca[:,:,2]-pca[:,:,1]).mean(1)),(pca[:,:,2]<pca[:,:,1]).sum())
print("estimated BP",paper[:10].mean(),paper[-10:].mean(),abs(paper-ref[:,0].mean(0)).mean())
def rows(path):
    with open(path,encoding="utf-8-sig") as f:return list(csv.DictReader(f))
methods=["BP","CBP","FFT-BP","FFT-CBP","Phase-BP","Amplitude-BP"]
runs={}
with open(out/"spectral.csv","w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["seed","method","first10","last10","task100","median_seconds_11_30","hours_100","worker_days_800x30"])
    for seed in (42,43):
        for m in methods:
            path=D/str(seed)/(m+".csv")
            if not path.exists(): continue
            r=[v for v in rows(path) if int(v["examples"])==60000]
            assert [int(v["task"]) for v in r]==list(range(1,101))
            a=runs[seed,m]=np.array([int(v["correct"])/600 for v in r])
            sec=np.median(np.diff([float(v["seconds"]) for v in r[9:30]]))
            vals=np.round([a[:10].mean(),a[-10:].mean(),a[-1],sec,sec/36,sec*24000/86400],5)
            print(seed,m,*vals)
            writer.writerow([seed,m,*vals])
print("Phase minimum lead over other seed 42 methods from 16",min((runs[42,"Phase-BP"]-runs[42,m])[15:].min() for m in methods if m!="Phase-BP"))
big=rows(D/"tasks.csv")
sec=np.array([float(row["seconds"]) for row in big])
t=np.median(sec[20:37])
print("large",len(sec),sec.sum()/3600,t,t*800/3600,t*24000/86400,big[-1])
for k,v in json.loads((D/"bench_cuda42.json").read_text())["times"].items():print("graph",k,2000/np.median(v))
times=np.loadtxt(D/"times.csv",delimiter=",",skiprows=1,usecols=(1,2))
print("CPU mean seconds",times[:3].mean(0),"CPU hours",times[:3].sum()/3600,"GPU hours",times[3]/3600)
for h in (100,2000):print(h,2*h*h+797*h+10)
colors=["#284776","#008373","#b35d15","#844ba1","#cc3d36","#767c89"]
x=np.arange(1,101)
for idx in range(2):
    fig,ax=plt.subplots(figsize=(9,3.7))
    for i,m in enumerate(methods[:6 if idx else 2]):
        y=runs[42,m] if idx else ref[:,i].mean(0)
        if not idx:
            sd=ref[:,i].std(0,ddof=1)
            ax.fill_between(x,y-sd,y+sd,color=colors[i],alpha=.17,lw=0)
        ax.plot(x,y,color=colors[i],label=m,lw=2 if i in (4,1) else 1.6,ls="--" if i in (2,3) else "-")
    ax.set(xticks=[1,*range(10,101,10)],xlim=(1,100),ylabel="Online accuracy (%)",xlabel="Task",ylim=(87,95))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#dce4e7")
    ax.tick_params(length=0,pad=5)
    ax.legend(ncol=3 if idx else 2,loc="lower center",bbox_to_anchor=(.5,1),frameon=False,fontsize=10)
    fig.tight_layout(pad=.4)
    fig.savefig(out/("spectral.svg" if idx else "reference.svg"))
