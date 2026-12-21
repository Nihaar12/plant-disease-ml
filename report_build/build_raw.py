import random, shutil, sys
from pathlib import Path
src = Path(sys.argv[1]); out = Path(sys.argv[2])
random.seed(42)
plan = {
 "blight": {"Potato___Early_blight":250,"Potato___Late_blight":250,"Tomato___Early_blight":250,"Tomato___Late_blight":250},
 "healthy": {"Potato___healthy":152,"Tomato___healthy":848},
 "leaf_spot": {"Tomato___Septoria_leaf_spot":334,"Tomato___Bacterial_spot":333,"Tomato___Target_Spot":333},
}
for cls, folders in plan.items():
    d = out/cls; d.mkdir(parents=True, exist_ok=True)
    for f,n in folders.items():
        files = sorted((src/f).iterdir()); random.shuffle(files)
        for p in files[:n]: shutil.copy2(p, d/f"{f}__{p.name}")
    print(cls, len(list(d.iterdir())))
