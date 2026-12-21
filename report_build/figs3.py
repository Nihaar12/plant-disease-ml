import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, FancyBboxPatch
plt.rcParams.update({"font.size":12})
# ---- Gantt timeline (half-month slots Aug..Dec 2026)
slots=["Aug\n1–15","Aug\n16–31","Sep\n1–15","Sep\n16–30","Oct\n1–15","Oct\n16–31","Nov\n1–15","Nov\n16–30","Dec\n1–15","Dec\n16–31"]
tasks=[("Problem identification & literature survey",0,2),("Dataset collection & preprocessing",2,2),("Baseline model (Random Forest)",3,1),
 ("CNN (ResNet-18) design & training",3,3),("Evaluation, Grad-CAM & calibration",5,2),("Web application development",4,4),
 ("Testing & integration",7,1),("Report writing & presentation",8,2)]
cols=["#1b5e20","#2e7d32","#388e3c","#43a047","#558b2f","#689f38","#7cb342","#9e9d24"]
fig,ax=plt.subplots(figsize=(11,4.8))
for i,(n,s,d) in enumerate(tasks):
    ax.barh(i,d,left=s,color=cols[i],edgecolor="black",height=0.6)
ax.set_yticks(range(len(tasks)),[t[0] for t in tasks],fontsize=11); ax.invert_yaxis()
ax.set_xticks([x+0.5 for x in range(10)],slots,fontsize=9.5); ax.set_xlim(0,10)
for x in range(11): ax.axvline(x,color="#ccc",lw=0.6,zorder=0)
ax.set_title("Project Timeline (Gantt Chart), 2026",fontweight="bold",fontsize=14)
ax.spines[["top","right"]].set_visible(False); plt.tight_layout(); plt.savefig("fig/gantt.png",dpi=170); plt.close()

# ---- Use case diagram
fig,ax=plt.subplots(figsize=(11,7.2)); ax.set_xlim(0,22.5); ax.set_ylim(2.2,17); ax.axis("off")
def actor(x,y,name):
    ax.add_patch(plt.Circle((x,y+1.6),0.45,fill=False,lw=2))
    ax.plot([x,x],[y+1.15,y-0.2],"k",lw=2); ax.plot([x-0.8,x+0.8],[y+0.7,y+0.7],"k",lw=2)
    ax.plot([x,x-0.7],[y-0.2,y-1.2],"k",lw=2); ax.plot([x,x+0.7],[y-0.2,y-1.2],"k",lw=2)
    ax.text(x,y-2.3,name,ha="center",fontsize=12,fontweight="bold")
ax.add_patch(Rectangle((4.2,3.6),14.4,12.8,fill=False,lw=2,ec="#1b5e20"))
ax.text(11.4,15.9,"Plant Disease Detection System",ha="center",fontsize=14,fontweight="bold",color="#1b5e20")
U=[("Select crop & language",14.6),("Upload leaf photo(s)",13.2),("Check image quality",11.8),("Get disease prediction\n& confidence",10.3),
   ("View Grad-CAM heatmap",8.8),("View precautions & measures",7.4),("Listen / download advisory",6.0),("View scan history",4.6)]
A=[("Prepare & split dataset",13.2),("Train & evaluate models",10.3),("View model metrics",7.4),("Deploy web application",4.6)]
pos={}
for n,y in U:
    ax.add_patch(Ellipse((8.4,y),6.4,1.15,fc="#e8f5e9",ec="#1b5e20",lw=1.6)); ax.text(8.4,y,n,ha="center",va="center",fontsize=10.5); pos[n]=(8.4,y)
for n,y in A:
    ax.add_patch(Ellipse((15.4,y),5.6,1.15,fc="#fff8e1",ec="#8d6e63",lw=1.6)); ax.text(15.4,y,n,ha="center",va="center",fontsize=10.5); pos[n]=(15.4,y)
actor(2,9.2,"Farmer / User"); actor(20.6,9.2,"Developer /\nAdmin")
for n,_ in U:
    if n=="Check image quality": continue
    x,y=pos[n]; ax.plot([2.8,x-3.2],[9.6,y],color="#555",lw=1)
for n,_ in A:
    x,y=pos[n]; ax.plot([19.8,x+2.8],[9.6,y],color="#555",lw=1)
# include
ax.annotate("",xy=(11.55,11.8),xytext=(11.55,10.3),arrowprops=dict(arrowstyle="-|>",ls="--",color="#c62828",lw=1.5,connectionstyle="arc3,rad=-0.6"))
ax.text(11.95,11.05,"«include»",fontsize=10,color="#c62828",ha="left",va="center")
ax.set_title("Use Case Diagram",fontweight="bold",fontsize=15)
plt.tight_layout(); plt.savefig("fig/use_case.png",dpi=160); plt.close()
