import json, urllib.request,urllib.error,sys,io,base64
from PIL import Image
import numpy as np
base=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8000"
def post(data):
    r=urllib.request.Request(base+"/api/analyze",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(r,timeout=10) as x:return x.status,json.load(x)
    except urllib.error.HTTPError as e:return e.code,json.load(e)
with urllib.request.urlopen(base+"/health") as f:assert json.load(f)["ready"]
with urllib.request.urlopen(base+"/") as f:assert "MorphoSSL" in f.read().decode()
s,d=post({"sample":0,"model":"ssl"});assert s==200 and d["synthetic"] and 0<=d["dice"]<=1
assert post({"sample":0,"model":"ssl"})[1]==d
imgs={}
for k in ("image","mask","truth_mask","overlay"):
    im=Image.open(io.BytesIO(base64.b64decode(d[k].split(",",1)[1])));assert im.size==(32,32);imgs[k]=np.asarray(im)
p=imgs["mask"]>0;t=imgs["truth_mask"]>0
assert abs(d["dice"]-2*(p&t).sum()/max(int(p.sum()+t.sum()),1))<1e-9
assert post({"sample":1,"model":"random"})[0]==200
assert post({"sample":180,"model":"ssl"})[0]==422
assert post({"sample":0,"model":"other"})[0]==400
# Cross-check saved offline predictions with endpoint.
from pathlib import Path
pred=np.load(Path(__file__).resolve().parent/"results"/"pred_ssl_11.npz")
assert np.array_equal(p,pred["masks"][0])
print("PASS: health, homepage, both encoders, deterministic output, png sizes, Dice recomputation, saved mask parity, invalid ID/model")
