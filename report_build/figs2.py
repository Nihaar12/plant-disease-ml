import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size":13})
# class distribution
fig,ax=plt.subplots(figsize=(7,4.2))
cls=["Blight","Healthy","Leaf Spot"]; tr=[700]*3; va=[150]*3; te=[150]*3
ax.bar(cls,tr,color="#2e7d32",label="Train (70%)"); ax.bar(cls,va,bottom=tr,color="#81c784",label="Validation (15%)")
ax.bar(cls,te,bottom=[a+b for a,b in zip(tr,va)],color="#c5e1a5",label="Test (15%)")
for i in range(3): ax.text(i,1010,"1,000",ha="center",fontweight="bold",fontsize=14)
ax.set_ylim(0,1150); ax.set_ylabel("Number of images"); ax.set_title("Images per Class (balanced)",fontweight="bold")
ax.legend(loc="lower center",ncol=3,fontsize=10,bbox_to_anchor=(0.5,-0.25)); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig/class_distribution.png",dpi=170); plt.close()
# residual block
fig,ax=plt.subplots(figsize=(5,6)); ax.set_xlim(0,10); ax.set_ylim(0,12); ax.axis("off")
def box(y,txt,fc):
    ax.add_patch(FancyBboxPatch((2.5,y),5,1.3,boxstyle="round,pad=0.05,rounding_size=0.25",fc=fc,ec="#1b5e20",lw=2))
    ax.text(5,y+0.65,txt,ha="center",va="center",fontsize=13,fontweight="bold")
ax.text(5,11.3,"Input  x",ha="center",fontsize=14,fontweight="bold")
box(8.6,"3×3 Conv + BN + ReLU","#c8e6c9"); box(6.0,"3×3 Conv + BN","#c8e6c9")
for y0,y1 in [(11.0,9.95),(8.6,7.35),(6.0,4.35)]: ax.annotate("",xy=(5,y1),xytext=(5,y0),arrowprops=dict(arrowstyle="-|>",lw=2,color="#1b5e20"))
ax.add_patch(plt.Circle((5,3.8),0.5,fc="#fff59d",ec="#1b5e20",lw=2)); ax.text(5,3.8,"+",ha="center",va="center",fontsize=22,fontweight="bold")
ax.annotate("",xy=(5,1.7),xytext=(5,3.3),arrowprops=dict(arrowstyle="-|>",lw=2,color="#1b5e20"))
ax.text(5,1.1,"ReLU  →  Output  F(x) + x",ha="center",fontsize=14,fontweight="bold")
ax.plot([5,8.8,8.8,5.5],[10.9,10.9,3.8,3.8],color="#c62828",lw=2.5)
ax.annotate("",xy=(5.5,3.8),xytext=(6.5,3.8),arrowprops=dict(arrowstyle="-|>",lw=2.5,color="#c62828"))
ax.text(9.1,7.3,"skip connection (x)",rotation=270,va="center",color="#c62828",fontsize=12,fontweight="bold")
plt.tight_layout(); plt.savefig("fig/residual_block.png",dpi=170); plt.close()
