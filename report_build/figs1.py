import random, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
from PIL import Image
random.seed(3)
S=Path(__file__).resolve().parent.parent/"data"/"raw"
# dataset sample grid (needs data/raw from STEP 1)
if S.exists():
    fig,axs=plt.subplots(3,4,figsize=(10,7.8))
    names={"blight":"Blight","healthy":"Healthy","leaf_spot":"Leaf Spot"}
    for r,c in enumerate(["blight","healthy","leaf_spot"]):
        files=sorted((S/c).iterdir()); random.shuffle(files)
        # pick varied crops
        pick=[]; seen=set()
        for f in files:
            k=f.name.split("__")[0]
            if k not in seen or len(seen)>=len({x.name.split('__')[0] for x in files}): pick.append(f); seen.add(k)
            if len(pick)==4: break
        for j,f in enumerate(pick):
            a=axs[r][j]; a.imshow(Image.open(f)); a.set_xticks([]); a.set_yticks([])
            a.set_title(f.name.split("__")[0].replace("___"," - ").replace("_"," "),fontsize=9)
        axs[r][0].set_ylabel(names[c],fontsize=14,fontweight="bold")
    plt.suptitle("Sample Leaf Images from the Dataset (PlantVillage)",fontsize=14,fontweight="bold")
    plt.tight_layout(); plt.savefig("fig/dataset_samples.png",dpi=160); plt.close()

# workflow diagram
def flow(path, steps, title, colors):
    fig,ax=plt.subplots(figsize=(12,3.2)); ax.set_xlim(0,len(steps)*2.4); ax.set_ylim(0,3); ax.axis("off")
    for i,(h,s) in enumerate(steps):
        x=i*2.4+0.15
        ax.add_patch(FancyBboxPatch((x,0.7),2.0,1.6,boxstyle="round,pad=0.05,rounding_size=0.2",fc=colors[i%len(colors)],ec="#1b5e20",lw=2))
        ax.text(x+1.0,1.85,h,ha="center",va="center",fontsize=12,fontweight="bold",color="#10311a",wrap=True)
        ax.text(x+1.0,1.15,s,ha="center",va="center",fontsize=9,color="#222")
        if i<len(steps)-1: ax.annotate("",xy=(x+2.35,1.5),xytext=(x+2.07,1.5),arrowprops=dict(arrowstyle="-|>",lw=2.2,color="#1b5e20"))
    ax.set_title(title,fontsize=15,fontweight="bold",color="#1b5e20")
    plt.tight_layout(); plt.savefig(path,dpi=170); plt.close()
greens=["#e8f5e9","#c8e6c9","#dcedc8","#f1f8e9"]
flow("fig/workflow.png",[("Data\nCollection","PlantVillage images"),("Pre-\nprocessing","Resize, normalize,\naugment"),("Data Split","70 / 15 / 15"),("Model\nTraining","ResNet-18 CNN\n+ RF baseline"),("Evaluation","Accuracy, F1,\nconfusion matrix"),("Web App","Flask: upload,\npredict, advise")],"Project Workflow",greens)
flow("fig/prediction_pipeline.png",[("Upload\nLeaf Photo","Farmer selects\ncrop & image"),("Quality\nCheck","Blur, light,\nis it a leaf?"),("Preprocess","128x128,\nnormalize"),("ResNet-18\nPrediction","Class +\nconfidence"),("Grad-CAM","Heatmap of\ninfected area"),("Advice","Precautions &\nmeasures (EN/HI)")],"Prediction Pipeline (Web Application)",greens)
