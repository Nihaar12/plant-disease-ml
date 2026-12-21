import json, sys, random, numpy as np, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0,"/home/claude/repo/plant-disease-ml")
from src.calibration import fit_temperature
from src.gradcam import generate_gradcam_overlay
plt.rcParams.update({"font.size":13})
D=Path("/home/claude/repo/plant-disease-ml/data/splits"); IMG=128
H=json.load(open("out/history.json")); hist=H["history"]; classes=H["classes"]
pretty={"blight":"Blight","healthy":"Healthy","leaf_spot":"Leaf Spot"}
ev=transforms.Compose([transforms.Resize((IMG,IMG)),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
m=models.resnet18(weights=None); m.fc=nn.Linear(512,3); m.load_state_dict(torch.load("out/best_resnet18.pt")); m.eval()
def logits(split):
    ds=datasets.ImageFolder(D/split,ev); L=[];Y=[]
    with torch.no_grad():
        for x,y in DataLoader(ds,64): L.append(m(x)); Y.append(y)
    return torch.cat(L),torch.cat(Y)
vl,vy=logits("val"); tl,ty=logits("test")
T=fit_temperature(vl,vy,Path("out/temperature.json"))
yp=tl.argmax(1).numpy(); yt=ty.numpy()
rep=classification_report(yt,yp,target_names=classes,output_dict=True)
cnn=dict(accuracy=accuracy_score(yt,yp),macro_f1=f1_score(yt,yp,average="macro"),report={c:rep[c] for c in classes})
cm=confusion_matrix(yt,yp)
# RF baseline (same as repo)
from src.train_baseline import load_split
Xtr,ytr,_=load_split(D/"train"); Xte,yte,_=load_split(D/"test")
rfp=RandomForestClassifier(n_estimators=150,random_state=42).fit(Xtr,ytr).predict(Xte)
rf=dict(accuracy=accuracy_score(yte,rfp),macro_f1=f1_score(yte,rfp,average="macro"))
ep=[h["epoch"] for h in hist]
for key,name,fn in [("acc","Accuracy","accuracy_curve.png"),("loss","Loss","loss_curve.png")]:
    fig,ax=plt.subplots(figsize=(7,4.3))
    ax.plot(ep,[h["train_"+key] for h in hist],"o-",color="#2e7d32",lw=2.5,label="Training")
    ax.plot(ep,[h["val_"+key] for h in hist],"s-",color="#ef6c00",lw=2.5,label="Validation")
    ax.set_xlabel("Epoch"); ax.set_xticks(ep[::2] if len(ep)>10 else ep); ax.set_ylabel(name); ax.set_title(f"Training vs Validation {name}",fontweight="bold"); ax.grid(alpha=.3); ax.legend()
    ax.spines[["top","right"]].set_visible(False); plt.tight_layout(); plt.savefig("fig/"+fn,dpi=170); plt.close()
fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap="Greens")
lab=[pretty[c] for c in classes]; ax.set_xticks(range(3),lab); ax.set_yticks(range(3),lab)
for i in range(3):
    for j in range(3): ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=20,fontweight="bold",color="white" if cm[i,j]>cm.max()/2 else "black")
ax.set_xlabel("Predicted",fontweight="bold"); ax.set_ylabel("Actual",fontweight="bold"); ax.set_title("Confusion Matrix (Test Set)",fontweight="bold")
plt.tight_layout(); plt.savefig("fig/confusion_matrix.png",dpi=170); plt.close()
fig,ax=plt.subplots(figsize=(7,4.3)); names=["Random Forest\n(colour histogram)","ResNet-18\n(CNN)"]
x=np.arange(2); a=[rf["accuracy"]*100,cnn["accuracy"]*100]; f=[rf["macro_f1"]*100,cnn["macro_f1"]*100]
b1=ax.bar(x-0.18,a,0.36,color="#2e7d32",label="Accuracy"); b2=ax.bar(x+0.18,f,0.36,color="#a5d6a7",label="Macro F1")
for b in list(b1)+list(b2): ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f"{b.get_height():.1f}",ha="center",fontweight="bold")
ax.set_xticks(x,names); ax.set_ylim(0,110); ax.set_ylabel("Score (%)"); ax.set_title("Model Comparison (Test Set)",fontweight="bold"); ax.legend(loc="lower right")
ax.spines[["top","right"]].set_visible(False); plt.tight_layout(); plt.savefig("fig/model_comparison.png",dpi=170); plt.close()
# gradcam: one correctly predicted diseased example per class
ds=datasets.ImageFolder(D/"test"); random.seed(7); picks=[]
for ci,c in enumerate(classes):
    idx=[i for i,(p,y) in enumerate(ds.samples) if y==ci and yp[i]==ci]; random.shuffle(idx); picks+= [(ds.samples[i][0],ci) for i in idx[:1]]
for ci in [classes.index("blight"),classes.index("leaf_spot")]:
    idx=[i for i,(p,y) in enumerate(ds.samples) if y==ci and yp[i]==ci]; random.shuffle(idx); picks.append((ds.samples[idx[1]][0],ci))
import base64,io
fig,axs=plt.subplots(2,len(picks),figsize=(3*len(picks),6.4))
for j,(p,ci) in enumerate(picks):
    pil=Image.open(p).convert("RGB"); x=ev(pil).unsqueeze(0).requires_grad_(True)
    b64=generate_gradcam_overlay(m,m.layer4[-1],x,pil,ci); ov=Image.open(io.BytesIO(base64.b64decode(b64)))
    conf=torch.softmax(m(x)/T,1)[0,ci].item()*100
    axs[0][j].imshow(pil); axs[0][j].set_title(f"{pretty[classes[ci]]}\n{conf:.1f}% confidence",fontsize=12,fontweight="bold")
    axs[1][j].imshow(ov)
    for a in (axs[0][j],axs[1][j]): a.axis("off")
plt.suptitle("Grad-CAM: where the model looks",fontweight="bold",fontsize=15); plt.tight_layout(); plt.savefig("fig/gradcam.png",dpi=150); plt.close()
R=dict(classes=classes,pretty=pretty,cnn=cnn,rf=rf,cm=cm.tolist(),temperature=T,img_size=IMG,epochs=len(hist),
 train_minutes=round(sum(h["sec"] for h in hist)/60),params_m=round(sum(p.numel() for p in m.parameters())/1e6,1),total_images=3000,
 best_val=max(h["val_acc"] for h in hist))
json.dump(R,open("results.json","w"),indent=1,default=float)
print(json.dumps({k:R[k] for k in ["cnn","rf","temperature","best_val","params_m","train_minutes"]},indent=1,default=float))
