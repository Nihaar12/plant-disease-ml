import subprocess, json, sys, re
n=int(subprocess.run(["pdfinfo","report.pdf"],capture_output=True,text=True).stdout.split("Pages:")[1].split()[0])
norm=lambda x: re.sub(r"\s+"," ",x).strip()
pages=[[norm(l) for l in subprocess.run(["pdftotext","-f",str(i),"-l",str(i),"-layout","report.pdf","-"],capture_output=True,text=True).stdout.splitlines()] for i in range(1,n+1)]
outline=json.load(open("outline.json"))
start=0
import re as _re
def disp(i):
    for l in reversed(pages[i]):
        m=_re.search(r"PANTNAGAR \| (\S+)$",l)
        if m: return m.group(1)
    return str(i+1)
res={}; cur=start; miss=[]
def find(text, from_):
    tx=norm(text)
    for i in range(from_, n):
        for l in pages[i]:
            if l==tx or (len(tx)>25 and l.startswith(tx[:40]) and "...." not in l): return i
    return None
for typ in ["h","fig","tab"]:
    cur=start
    for e in outline:
        if (typ=="h" and e["type"] in("h1","h2")) or e["type"]==typ:
            i=find(e["text"],cur)
            if i is None: miss.append(e["text"]); continue
            res[e["text"]]=disp(i); cur=i
old=json.load(open("pages.json")) if len(sys.argv)>1 else None
json.dump(res,open("pages.json","w"),indent=0)
print(n,"pages; resolved",len(res),"missing",miss, "STABLE" if old==res else "")
