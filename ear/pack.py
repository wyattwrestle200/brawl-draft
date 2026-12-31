#!/usr/bin/env python3
"""pack.py lex.json - writes tool/pwa/ear.json (word list) and stamps the version into the page, so phones fetch the new listener once."""
import hashlib,json,os,re,sys
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","tool")
L=json.load(open(sys.argv[1]));b=open(R+"/pwa/ear.bin","rb").read();w=open(R+"/pwa/ear.wasm","rb").read();js=open(R+"/pwa/ear-worker.js","rb").read()+open(R+"/pwa/ear-mic.js","rb").read()
v=hashlib.sha256(b+w+js+json.dumps(L).encode()).hexdigest()[:8];json.dump({"phones":L["phones"],"size":len(b),"words":L["words"]},open(R+"/pwa/ear.json","w"),separators=(",",":"))
p=R+"/index.html";s=open(p,encoding="utf-8").read();s,n=re.subn(r'const EARV="[^"]*"',f'const EARV="{v}"',s);assert n==1;open(p,"w",encoding="utf-8").write(s);print(v,len(b))
