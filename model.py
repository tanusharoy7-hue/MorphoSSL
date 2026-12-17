"""CPU-only masked latent prediction on microscopy-like synthetic tiles.
All labels are held out of pretraining. This is not a clinical model.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from pathlib import Path
CLASSES=("round-rich","elongated-rich","ring-structured")
SIZE=32
R=3
PATCH=7
DIM=PATCH*PATCH*3 + PATCH*PATCH
HIDDEN=64
LATENT=32
TARGET=12

def make_dataset(per_class,seed):
    """Procedural H&E-inspired color textures, not actual human tissue.
    Segmentation target is the union of generated nuclear ellipses.
    Morphology categories refer only to generator parameters.
    """
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:SIZE,:SIZE].astype(np.float32)
    images=[]; masks=[]; labels=[]
    for k in range(3):
        for i in range(per_class):
            # Smooth heterogeneous pale-pink matrix, independent nuisance stain variation.
            coarse=gaussian_filter(rng.normal(size=(SIZE,SIZE)),1.8)
            coarse=coarse/(coarse.std()+1e-6)
            stain=rng.uniform(.65,1.35)
            base=np.asarray([.91,.72,.79])+rng.normal(0,.045,3)
            im=base[None,None,:]+coarse[:,:,None]*np.array([.027,.038,.025])
            im+=rng.normal(0,.022,(SIZE,SIZE,3))
            # Pale gland-like lumen in ring category, with irregular position and radius.
            cx,cy=rng.uniform(12,20,2); rad=rng.uniform(6,10)
            if k==2:
                rr=np.sqrt((xx-cx)**2+(yy-cy)**2)
                lumen=rr<rad*.55
                im[lumen]=np.clip(base+.09,0,1)
            nuclear=np.zeros((SIZE,SIZE),bool); alpha=np.zeros((SIZE,SIZE),np.float32)
            n=int(rng.integers(17,30))
            for j in range(n):
                if k==2 and rng.random()<.72:
                    th=rng.uniform(0,2*np.pi); d=rad+rng.normal(0,1.6)
                    px=cx+d*np.cos(th); py=cy+d*np.sin(th)
                else:
                    px,py=rng.uniform(-1,SIZE+1,2)
                if k==1 and rng.random()<.75:
                    ra=rng.uniform(1.8,3.4); rb=rng.uniform(.65,1.35)
                else:
                    ra=rng.uniform(1.15,2.3); rb=ra*rng.uniform(.70,1.05)
                th=rng.uniform(0,np.pi); dx=xx-px;dy=yy-py
                q=((dx*np.cos(th)+dy*np.sin(th))/ra)**2+((-dx*np.sin(th)+dy*np.cos(th))/rb)**2
                nuclear |= q<=1
                soft=np.clip((1.22-q)/.5,0,1)*rng.uniform(.67,.96)
                alpha=np.maximum(alpha,soft.astype(np.float32))
            nuc=np.clip(np.array([.46,.25,.58])*stain+rng.normal(0,.025,3),.12,.83)
            im=im*(1-alpha[:,:,None])+nuc*alpha[:,:,None]
            im=np.clip(im+rng.normal(0,.009,im.shape),0,1)
            images.append(np.rint(im*255).astype(np.uint8)); masks.append(nuclear.astype(np.uint8));labels.append(k)
    ids=rng.permutation(len(labels))
    return np.asarray(images)[ids],np.asarray(masks)[ids],np.array(labels)[ids]

def patches(im):
    """Return one flattened 7x7 RGB neighborhood per pixel, reflect-padded."""
    im=np.asarray(im,dtype=np.float32)/127.5-1.0
    pad=np.pad(im,((R,R),(R,R),(0,0)),mode="reflect")
    p=np.lib.stride_tricks.sliding_window_view(pad,(PATCH,PATCH),axis=(0,1))
    return p.transpose(0,1,3,4,2).reshape(-1,PATCH,PATCH,3).copy()

def context(p):
    """Remove central 3x3 pixels; concatenate explicit visibility indicators."""
    p=p.copy()
    p[:,2:5,2:5,:]=0
    m=np.ones((len(p),PATCH,PATCH),np.float32);m[:,2:5,2:5]=0
    return np.concatenate((p.reshape(len(p),-1),m.reshape(len(p),-1)),axis=1)

def target_pixels(p):
    return p[:,2:5,2:5,:].reshape(len(p),27)

class Network:
    """196 -> 64 -> 32 encoder -> 12-dimensional latent predictor."""
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.W=[(rng.normal(size=(a,b))*np.sqrt(2/a)).astype(np.float32) for a,b in [(DIM,HIDDEN),(HIDDEN,LATENT),(LATENT,TARGET)]]
        self.b=[np.zeros(b,np.float32) for b in [HIDDEN,LATENT,TARGET]]
        self.m=[np.zeros_like(p) for p in self.params];self.v=[np.zeros_like(p) for p in self.params];self.t=0
    @property
    def params(self):return [p for pair in zip(self.W,self.b) for p in pair]
    def encode(self,x):
        h=x@self.W[0]+self.b[0];h=np.maximum(h,.1*h)
        z=h@self.W[1]+self.b[1];return np.maximum(z,.1*z)
    def predict(self,x):return self.encode(x)@self.W[2]+self.b[2]
    def step(self,x,y,lr=.001):
        a=x@self.W[0]+self.b[0]; h=np.maximum(a,.1*a)
        v=h@self.W[1]+self.b[1];z=np.maximum(v,.1*v)
        out=z@self.W[2]+self.b[2]
        err=out-y;g=2*err/err.size
        gz=(g@self.W[2].T)*np.where(v>0,1,.1)
        gh=(gz@self.W[1].T)*np.where(a>0,1,.1)
        grads=[x.T@gh,gh.sum(0),h.T@gz,gz.sum(0),z.T@g,g.sum(0)]
        self.t+=1
        for p,d,m,vv in zip(self.params,grads,self.m,self.v):
            d=d.astype(np.float32);m*=.9;m+=.1*d;vv*=.999;vv+=.001*d*d
            p-=lr*(m/(1-.9**self.t))/(np.sqrt(vv/(1-.999**self.t))+1e-8)
        return float(np.mean(err**2))
    def save(self,path):
        np.savez_compressed(path,**{f"p{i}":v for i,v in enumerate(self.params)})
    def load(self,path):
        with np.load(path,allow_pickle=False) as d:
            for i,p in enumerate(self.params):p[:]=d[f"p{i}"]

def pretrain(images,seed,epochs=16):
    """Masked context-to-target latent prediction.
    PCA is fitted on unlabeled training target blocks only. No classification/mask labels.
    """
    rng=np.random.default_rng(seed+100)
    sampled=[]
    for im in images:
        p=patches(im)
        sampled.append(p[rng.choice(len(p),64,replace=False)])
    p=np.concatenate(sampled)
    X=context(p)
    T=target_pixels(p)
    pca=PCA(n_components=TARGET,whiten=True,random_state=0).fit(T)
    Y=pca.transform(T).astype(np.float32)
    net=Network(seed); hist=[]
    for e in range(epochs):
        losses=[]
        for ix in np.array_split(rng.permutation(len(X)),int(np.ceil(len(X)/256))):
            losses.append(net.step(X[ix],Y[ix]))
        hist.append(float(np.mean(losses)))
        if e==0 or (e+1)%4==0:print(seed,"epoch",e+1,"latent MSE",hist[-1],flush=True)
    return net,pca,hist

def feature_maps(images,net):
    """Every pixel gets the masked context embedding plus its observed RGB values.
    RGB is appended identically to both random and SSL encoders, so exact central
    color evidence is available for downstream segmentation but not pretraining.
    """
    maps=[]
    for im in images:
        p=patches(im)
        z=net.encode(context(p))
        rgb=p[:,3,3,:]
        maps.append(np.concatenate((z,rgb),axis=1).astype(np.float32))
    return np.stack(maps)

def image_features(maps):
    # pool local feature distribution; no labels used.
    return np.concatenate((maps.mean(1),maps.std(1)),axis=1)

def balanced_indices(y,per_class,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.where(y==c)[0],per_class,replace=False) for c in np.unique(y)])
