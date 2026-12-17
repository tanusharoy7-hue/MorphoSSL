"""Optional real-image classification experiment (requires separately downloaded PathMNIST).
No real-image results are bundled. Download pathmnist.npz from the official MedMNIST record.
The module uses official train/test splits; the classification-only dataset has no nucleus masks.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from model import *
from train import fit_head,predict_head
from sklearn.metrics import accuracy_score,f1_score
import argparse,json,hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--unlabeled",type=int,default=1200)
    p.add_argument("--test-per-class",type=int,default=100)
    p.add_argument("--budgets",nargs="+",type=int,default=[2,10,30,100])
    p.add_argument("--output",default="results/pathmnist_real")
    a=p.parse_args()
    path=Path(a.data)
    if not path.is_file():raise SystemExit("Download pathmnist.npz from https://zenodo.org/records/5208230 and pass its local path.")
    with np.load(path,allow_pickle=False) as d:
        X,y,T,ty=d["train_images"],d["train_labels"].reshape(-1),d["test_images"],d["test_labels"].reshape(-1)
    if X.ndim!=4 or X.shape[-1]!=3 or T.shape[1:]!=X.shape[1:]:
        raise ValueError("Expected RGB tile arrays with matching dimensions")
    rng=np.random.default_rng(101)
    u=rng.choice(len(X),min(a.unlabeled,len(X)),replace=False)
    classes=np.unique(y)
    if not np.array_equal(classes,np.unique(ty)):raise ValueError("Train/test classes differ")
    numtest=min(a.test_per_class,min(int((ty==c).sum()) for c in classes))
    ti=balanced_indices(ty,numtest,303)
    budgets=sorted(set(a.budgets))
    if not budgets or min(budgets)<1 or max(budgets)>min(int((y==c).sum()) for c in classes):raise ValueError("Invalid class label budget")
    # Pretraining receives images and no labels. Labeled subsets chosen from official training only.
    ssl,_,hist=pretrain(X[u],a.seed,a.epochs)
    maxids=balanced_indices(y,max(budgets),a.seed+900)
    ids_by_budget={b:np.concatenate([maxids[y[maxids]==c][:b] for c in classes]) for b in budgets}
    out={"dataset_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"seed":a.seed,
         "pretrain_images":len(u),"test_images":len(ti),"pretext_loss":hist,"models":{}}
    for mode,net in [("random",Network(a.seed)),("ssl",ssl)]:
        testf=image_features(feature_maps(T[ti],net));trainf=image_features(feature_maps(X[maxids],net))
        location={int(idx):j for j,idx in enumerate(maxids)};records=[]
        for b,ids in ids_by_budget.items():
            j=np.array([location[int(idx)] for idx in ids])
            sc,h=fit_head(trainf[j],y[ids]);pred=predict_head(sc,h,testf)
            records.append({"labels_per_class":b,"accuracy":float(accuracy_score(ty[ti],pred)),
                            "macro_f1":float(f1_score(ty[ti],pred,average="macro"))})
        out["models"][mode]=records
    P=Path(a.output);P.mkdir(parents=True,exist_ok=True)
    (P/f"run_{a.seed}.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
