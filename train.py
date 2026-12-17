import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
from model import *
import argparse, time, json, csv
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
BUDGETS=(2,10,30,200)

def fit_head(X,y):
    sc=StandardScaler().fit(X)
    model=RidgeClassifier(alpha=1.,class_weight="balanced").fit(sc.transform(X),np.asarray(y,dtype=np.int64))
    return sc,model

def predict_head(sc,head,X):
    return head.predict(sc.transform(X))

def save_heads(path,cs,cl,ss,sl):
    np.savez_compressed(path,cmean=cs.mean_,cscale=cs.scale_,cw=cl.coef_,cb=cl.intercept_,smean=ss.mean_,sscale=ss.scale_,sw=sl.coef_,sb=sl.intercept_)

def segmentation_metrics(pred,masks):
    p=pred.astype(bool);m=masks.astype(bool)
    intersection=(p&m).sum(1); total=p.sum(1)+m.sum(1)
    union=(p|m).sum(1)
    return {"dice":float(np.mean(2*intersection/np.maximum(total,1))),
            "iou":float(np.mean(intersection/np.maximum(union,1))),
            "pixel_accuracy":float(np.mean(p==m))}
def evaluate(train,mask,y,test,tm,ty,net,seed,mode):
    trainmaps=feature_maps(train,net)
    testmaps=feature_maps(test,net)
    cf=image_features(trainmaps);tf=image_features(testmaps)
    flatmask=mask.reshape(len(mask),-1);flat_test=tm.reshape(len(tm),-1)
    records=[]
    for budget in BUDGETS:
        ids=balanced_indices(y,budget,seed+900) # same labeled images for both conditions
        # deterministic sample positions; same for both modes and all budgets
        rng=np.random.default_rng(seed+800)
        ix=rng.integers(0,trainmaps.shape[1],size=(len(train),128))
        X=trainmaps[ids[:,None],ix[ids]].reshape(-1,trainmaps.shape[-1])
        Y=flatmask[ids[:,None],ix[ids]].reshape(-1)
        cs,cl=fit_head(cf[ids],y[ids]);ss,sl=fit_head(X,Y)
        cp=predict_head(cs,cl,tf)
        sp=predict_head(ss,sl,testmaps.reshape(-1,testmaps.shape[-1])).reshape(flat_test.shape)
        metrics={"labels_per_class":budget,"labeled_images":int(len(ids)),"fraction":len(ids)/len(train),
                 "accuracy":float(accuracy_score(ty,cp)),"macro_f1":float(f1_score(ty,cp,average="macro")),
                 **segmentation_metrics(sp,flat_test),"confusion":confusion_matrix(ty,cp,labels=[0,1,2]).tolist()}
        records.append(metrics);print(seed,mode,budget,metrics,flush=True)
        if budget==10:
            save_heads(OUT/f"heads_{mode}_{seed}.npz",cs,cl,ss,sl)
            np.savez_compressed(OUT/f"pred_{mode}_{seed}.npz",classes=cp,masks=sp.reshape(tm.shape))
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=11);p.add_argument("--epochs",type=int,default=16);a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    train,mask,y=make_dataset(200,101);test,tm,ty=make_dataset(60,303)
    start=time.perf_counter()
    ssl,pca,h=pretrain(train,a.seed,a.epochs)
    random=Network(a.seed)
    # Independently sampled held-out target contexts, no labels used to score pretext.
    rng=np.random.default_rng(808)
    p=np.concatenate([patches(im)[rng.choice(SIZE*SIZE,32,replace=False)] for im in test])
    tgt=pca.transform(target_pixels(p)).astype(np.float32);ctx=context(p)
    latent={"random_mse":float(np.mean((random.predict(ctx)-tgt)**2)),
            "ssl_mse":float(np.mean((ssl.predict(ctx)-tgt)**2)),
            "zero_predictor_mse":float(np.mean(tgt**2))}
    print("heldout pretext",latent,flush=True)
    out={"seed":a.seed,"epochs":a.epochs,"pretext_loss":h,"heldout_pretext":latent,"models":{}}
    for mode,net in [("random",random),("ssl",ssl)]:
        net.save(OUT/f"encoder_{mode}_{a.seed}.npz")
        out["models"][mode]=evaluate(train,mask,y,test,tm,ty,net,a.seed,mode)
    out["seconds"]=time.perf_counter()-start
    (OUT/f"run_{a.seed}.json").write_text(json.dumps(out,indent=2))
    print("DONE",a.seed,flush=True)
if __name__=="__main__":main()
