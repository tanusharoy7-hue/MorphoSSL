"""Educational synthetic morphology demo. Does not accept patient images or diagnose."""
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
import numpy as np
from PIL import Image
import base64,io
from model import *
ROOT=Path(__file__).resolve().parent
app=FastAPI(title="MorphoSSL — Synthetic microscopy research")
TEST,MASKS,LABELS=make_dataset(60,303)
MODELS={}
for mode in ("random","ssl"):
    p=ROOT/"results"/f"encoder_{mode}_11.npz";h=ROOT/"results"/f"heads_{mode}_11.npz"
    if p.exists() and h.exists():
        n=Network(0);n.load(p)
        with np.load(h,allow_pickle=False) as d: head={k:d[k] for k in d.files}
        MODELS[mode]=(n,head)

def png(arr):
    p=io.BytesIO();Image.fromarray(arr.astype(np.uint8)).save(p,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(p.getvalue()).decode()
class Query(BaseModel):
    sample:int=Field(default=0,ge=0,lt=180)
    model:str="ssl"
@app.get("/")
def home():return FileResponse(ROOT/"static"/"index.html")
@app.get("/health")
def health():return {"ready":len(MODELS)==2,"count":len(TEST)}
@app.post("/api/analyze")
def analyze(q:Query):
    if q.model not in ("ssl","random"):raise HTTPException(400,"Select ssl or random.")
    if q.model not in MODELS:raise HTTPException(503,"Checkpoint unavailable.")
    net,h=MODELS[q.model];im=TEST[q.sample];truth=MASKS[q.sample].astype(bool)
    fm=feature_maps(im[None],net)[0];cf=image_features(fm[None])[0]
    scores=((cf-h["cmean"])/h["cscale"])@h["cw"].T+h["cb"]
    pred=int(scores.argmax())
    logits=((fm-h["smean"])/h["sscale"])@h["sw"].reshape(-1)+h["sb"].item()
    seg=(logits>0).reshape(truth.shape)
    dice=float(2*np.sum(seg&truth)/max(int(np.sum(seg)+np.sum(truth)),1))
    overlay=im.copy();overlay[seg]=(0.42*im[seg]+.58*np.array([24,190,180])).astype(np.uint8)
    return {"sample":q.sample,"model":q.model,"truth":CLASSES[int(LABELS[q.sample])],
            "prediction":CLASSES[pred],"dice":dice,"image":png(im),"mask":png(seg*255),
            "truth_mask":png(truth*255),"overlay":png(overlay),"synthetic":True}
