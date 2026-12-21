import json, sys, time
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
torch.manual_seed(42)
D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
EPOCHS = int(sys.argv[3]); IMG=int(sys.argv[4])
norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
tr = transforms.Compose([transforms.Resize((IMG,IMG)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(15),transforms.ColorJitter(0.15,0.15),transforms.ToTensor(),norm])
ev = transforms.Compose([transforms.Resize((IMG,IMG)),transforms.ToTensor(),norm])
tds=datasets.ImageFolder(D/"train",tr); vds=datasets.ImageFolder(D/"val",ev); sds=datasets.ImageFolder(D/"test",ev)
tl=DataLoader(tds,32,shuffle=True,num_workers=2); vl=DataLoader(vds,64,num_workers=2); sl=DataLoader(sds,64,num_workers=2)
m=models.resnet18(weights=None)
pass
m.fc=nn.Linear(512,len(tds.classes))
crit=nn.CrossEntropyLoss(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=2e-3,epochs=EPOCHS,steps_per_epoch=len(tl))
def run(loader,train):
    m.train(train); L=C=N=0
    with torch.set_grad_enabled(train):
        for x,y in loader:
            o=m(x); l=crit(o,y)
            if train: opt.zero_grad(); l.backward(); opt.step(); sched.step()
            L+=l.item()*len(y); C+=(o.argmax(1)==y).sum().item(); N+=len(y)
    return L/N, C/N
hist=[]; best=0
for e in range(1,EPOCHS+1):
    t=time.time(); trl,tra=run(tl,True); vll,vla=run(vl,False)
    hist.append(dict(epoch=e,train_loss=trl,train_acc=tra,val_loss=vll,val_acc=vla,sec=time.time()-t))
    print(hist[-1],flush=True)
    if vla>=best: best=vla; torch.save(m.state_dict(),OUT/"best_resnet18.pt")
    json.dump(dict(classes=tds.classes,history=hist),open(OUT/"history.json","w"),indent=1)
