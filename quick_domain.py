import numpy as np, pandas as pd, os
from PIL import Image, ImageDraw
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent / "nppe-1-26-t-3-dl-gen-ai"
train = pd.read_csv(ROOT / "train.csv"); test = pd.read_csv(ROOT / "test.csv")
rng = np.random.default_rng(0)

# ---------- montage: 3 train per class (60) + 60 test ----------
cols, rows, cell = 10, 12, 120
canvas = Image.new("RGB", (cols*cell, rows*cell), (255,255,255))
draw = ImageDraw.Draw(canvas)
items = []
for c in range(20):
    idx = train.index[train["label"] == c][:3].tolist()
    for i in idx:
        items.append((ROOT/"train"/f"{train['id'].iloc[i]}.jpg", f"T{c}"))
te_idx = rng.choice(len(test), 60, replace=False)
for i in te_idx:
    items.append((ROOT/"test"/f"{test['id'].iloc[i]}.jpg", "TEST"))
for k,(p,lab) in enumerate(items[:cols*rows]):
    r,c = divmod(k, cols)
    with Image.open(p) as im:
        im = im.convert("RGB").resize((cell,cell), Image.BILINEAR)
        canvas.paste(im, (c*cell, r*cell))
        draw.text((c*cell+3, r*cell+3), lab, fill=(255,0,0))
canvas.save(Path(__file__).parent/"domain_montage.png")
print("montage saved", canvas.size)

# ---------- fast domain classifier on 1000+1000 ----------
def feat(ids, folder):
    F=[]; S=[]
    for i,img_id in enumerate(ids):
        p=folder/f"{img_id}.jpg"
        sz=os.path.getsize(p)
        with Image.open(p) as im:
            a=np.asarray(im.convert("RGB").resize((32,32), Image.BILINEAR), dtype=np.float32)/255.0
            g=np.asarray(im.convert("L").resize((32,32), Image.BILINEAR), dtype=np.float32)/255.0
        F.append(a.reshape(-1))
        m=a.reshape(-1,3); mx=m.max(1); mn=m.min(1)
        sat=(mx-mn).mean(); br=m.mean(); con=m.std()
        lap=(4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]).var()
        S.append([br,sat,con,lap,np.log1p(sz)])
    return np.array(F), np.array(S)

itr=rng.choice(len(train),1000,replace=False); ite=rng.choice(len(test),1000,replace=False)
Xtr,Str=feat(train['id'].iloc[itr].tolist(), ROOT/"train")
Xte,Ste=feat(test['id'].iloc[ite].tolist(), ROOT/"test")
X=np.concatenate([Xtr,Xte]); y=np.concatenate([np.zeros(1000),np.ones(1000)])
for C in [0.01,0.1,1.0]:
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,C=C))
    auc=cross_val_score(clf,X,y,cv=3,scoring='roc_auc')
    print(f"pixel32 domain AUC C={C}: {auc.mean():.4f} +/- {auc.std():.4f}")
S=np.concatenate([Str,Ste])
clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
auc=cross_val_score(clf,S,y,cv=3,scoring='roc_auc')
print(f"global stats domain AUC: {auc.mean():.4f} +/- {auc.std():.4f}")

print("\nstat train_mean test_mean train_med test_med")
for j,name in enumerate(["brightness","saturation","contrast","log_lap","log_filesize"]):
    print(f"{name:12s} {Str[:,j].mean():8.4f} {Ste[:,j].mean():8.4f} {np.median(Str[:,j]):8.4f} {np.median(Ste[:,j]):8.4f}")
