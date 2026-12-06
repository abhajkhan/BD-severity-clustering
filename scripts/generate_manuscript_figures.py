"""D20: render figures locally; no clustering refit or data export."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

p=argparse.ArgumentParser()
p.add_argument("--matrix", type=Path, help="CSV of 168 scaled features, no index")
p.add_argument("--labels", type=Path, help="One-column CSV with header, same row order")
p.add_argument("--features", nargs=10, help="Exact encoded column names in Table 3 row order")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--static-only", action="store_true")
a=p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
def save(fig,n):
    fig.savefig(a.out / f"figure{n}.pdf", bbox_inches="tight")
    plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5))
ax.axis("off")
steps=["367 clinical records × 430 variables","Select 87 variables; clean; remove 25 duplicate rows","Iterative numeric imputation; conditional categorical recoding; Unknown","Dummy encoding and min–max scaling: 342 × 168","K-means / Ward / GMM: k = 2–10","Internal metrics; exploratory k = 3; agreement and clinical profiles","Sensitivity: exclude 64 Unknown indicators; refit on 104 features"]
for i,s in enumerate(steps):
    y=.94-i*.145
    ax.text(.5,y,s,ha="center",va="center",bbox=dict(boxstyle="round,pad=.45",fc="white",ec="black"),transform=ax.transAxes)
    if i: ax.annotate("",(.5,y+.035),(.5,y+.11),xycoords=ax.transAxes,arrowprops=dict(arrowstyle="->"))
save(fig,1)
k=np.arange(2,11)
series=[
("Silhouette",[.2902,.2652,.2706,.1635,.1958,.1665,.1787,.1445,.1382],[.3648,.2454,.2678,.2733,.2805,.1915,.1874,.1872,.1890]),
("Davies–Bouldin",[1.5151,1.4326,1.3840,2.3534,2.2479,2.2301,2.3844,2.5978,2.7163],[.8884,1.6453,1.3946,1.3914,1.3591,2.1719,2.2946,2.2979,2.3455]),
("Calinski–Harabasz",[120.44,124.62,113.44,84.07,81.54,68.72,62.60,56.60,50.47],[123.55,114.87,111.90,94.68,80.67,70.61,62.57,56.33,51.13]),
("K-means WCSS",[5248.71,4096.31,3541.84,3557.86,3211.39,3186.18,3074.50,3012.01,3001.34],None),
("GMM AIC",[-199330,-206914,-242852,-242644,-252710,-230200,-255723,-258143,-241673],None),
("GMM BIC",[-89160,-41656,-22508,32788,77808,155405,184970,237636,309194],None)]
fig,axes=plt.subplots(3,2,figsize=(7,8),layout="constrained")
for i,(ax,(name,v,w)) in enumerate(zip(axes.flat,series)):
    ax.plot(k,v,"ko-",ms=3,label="K-means/GMM" if w else None)
    if w: ax.plot(k,w,"s--",color=".45",ms=3,label="Ward")
    ax.axvline(3,color=".65",ls=":")
    ax.set(title=f"{chr(65+i)}. {name}",xlabel="k",xticks=k)
    if i==0: ax.legend(fontsize=7)
save(fig,2)
fig,axes=plt.subplots(2,3,figsize=(8,5.5),layout="constrained")
ax=axes.flat[0]
ax.plot([.699243,1],[0,0],"k-");ax.plot(.965737,0,"ko");ax.set(xlim=(0,1.03),yticks=[],title="A. Seed ARI: range and mean",xlabel="ARI")
for i,(name,orig,red) in enumerate([("Silhouette",[.2652,.2454],[.1633,.1554]),("Davies–Bouldin",[1.4326,1.6453],[2.0014,1.9787]),("Calinski–Harabasz",[124.62,114.87],[59.55,56.70])],1):
    ax=axes.flat[i];x=np.arange(2)
    ax.bar(x-.18,orig,.36,color=".25",label="Original")
    ax.bar(x+.18,red,.36,color=".75",edgecolor="black",label="Reduced")
    ax.set(xticks=x,xticklabels=["K/G","Ward"],title=f"{chr(65+i)}. {name}")
    if i==1: ax.legend(fontsize=7)
for i,(name,v) in enumerate([("ARI",[.8418,.6468]),("NMI",[.8124,.6261])],4):
    ax=axes.flat[i];ax.bar(["K/G","Ward"],v,color=".4");ax.set(ylim=(0,1),title=f"{chr(65+i)}. Original vs reduced {name}")
save(fig,5)
if a.static_only: raise SystemExit(0)
if not (a.matrix and a.labels and a.features): p.error("Provide --matrix, --labels and ten --features, or --static-only")
X=pd.read_csv(a.matrix)
L=pd.read_csv(a.labels)
if X.shape!=(342,168) or L.shape!=(342,1) or not np.isfinite(X.to_numpy(dtype=float)).all(): raise ValueError("Unexpected matrix or label dimensions/values")
if len(set(a.features))!=10: raise ValueError("Feature names must be distinct")
Y=X[a.features].to_numpy(dtype=float)
if not np.isin(Y,[0,1]).all(): raise ValueError("Expected binary indicators")
labels=L.iloc[:,0].to_numpy()
expected=np.array([[0,100,2.4,2.4,95.1,2.4,4.9,95.1,7.3,0],[93.4,0,99.1,0,99.1,0,0,99.1,2.8,.9],[91.8,1.5,96.4,47.7,1.5,61.5,75.4,0,84.6,17.9]])
groups=[]
for i,n in enumerate([41,106,195]):
    matches=[g for g in pd.unique(labels) if sum(labels==g)==n]
    if len(matches)!=1: raise ValueError("Cluster sizes do not match")
    g=matches[0]
    if not np.allclose(np.round(Y[labels==g].mean(axis=0)*100,1),expected[i],atol=.001): raise ValueError("Clinical proportions do not match; check row order and features")
    groups.append(g)
if len(pd.unique(labels))!=3: raise ValueError("Expected three clusters")
z=PCA(n_components=2,svd_solver="full").fit_transform(X)
fig,ax=plt.subplots(1,2,figsize=(7,3.4),layout="constrained")
for i,g in enumerate(groups):
    ax[0].scatter(z[labels==g,0],z[labels==g,1],s=12,alpha=.65,marker=["o","^","s"][i],label=f"C{i}",color=[".15",".45",".7"][i])
ax[0].set(xlabel="PC1",ylabel="PC2",title="A. PCA projection");ax[0].legend()
ax[1].bar(["C0","C1","C2"],[41,106,195],color=[".15",".45",".7"]);ax[1].set(ylabel="Clinical records",title="B. Cluster sizes")
save(fig,3)
names=["Elevated mood: Yes","Elevated mood: Unknown","Reduced need for sleep: Yes","Guilt: Yes","Guilt: Unknown","Worthlessness: Yes","Poor concentration: Yes","Poor concentration: Unknown","Depressive episodes: Yes","Suicide attempt: Yes"]
fig,ax=plt.subplots(figsize=(5.5,5),layout="constrained")
v=np.array([Y[labels==g].mean(axis=0)*100 for g in groups]).T
im=ax.imshow(v,vmin=0,vmax=100,cmap="Greys",aspect="auto")
ax.set(xticks=range(3),xticklabels=["C0","C1","C2"],yticks=range(10),yticklabels=names)
for i in range(10):
    for j in range(3): ax.text(j,i,f"{v[i,j]:.1f}",ha="center",va="center",color="white" if v[i,j]>60 else "black")
fig.colorbar(im,ax=ax,label="Records (%)")
save(fig,4)
