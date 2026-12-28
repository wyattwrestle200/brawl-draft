from playwright.sync_api import sync_playwright
import json,numpy as np,itertools as I
JS='''(()=>{let s=12345;const R=()=>(s=s*16807%2147483647)/2147483647;const O=[0,1,1,0,0,1],out=[];const P11=names().filter(n=>ent(n).o&&ent(n).l>=11);
for(const md in POOL)for(const mp of POOL[md]){S.md=md;S.map=mp;const L=LW.leg[mp];if(!L){out.push([md,mp,"noleg"]);continue}
const N=names(),w=N.map(n=>L.b[n]||0);const draw=u=>{let t=0;N.forEach((n,i)=>{if(!u.has(n))t+=w[i]});let r=R()*t;for(let i=0;i<N.length;i++){if(u.has(N[i]))continue;r-=w[i];if(r<=0)return N[i]}return null};
for(let k=0;k<REP;k++){const u=new Set();for(let i=0;i<6;i++)if(R()<.85)u.add(draw(u));const pos=k%6,al=[],en=[];for(let i=0;i<pos;i++){const x=draw(u);u.add(x);(O[i]===O[pos]?al:en).push(x)}
const r=recList({al,en,used:u}),m={};r.forEach(x=>m[x.n]=+x.w.toFixed(4));out.push([md,mp,pos,P11.map(n=>m[n]||0)])}}
return{P11,out,mb:MODES,rec:Object.fromEntries(P11.map(n=>[n,(RK.games||[]).length?1:0]))}})()'''
with sync_playwright() as p:
    b=p.chromium.launch();g=b.new_context(service_workers='block').new_page();g.goto('http://127.0.0.1:8941/index.html');g.wait_for_timeout(7000)
    d=g.evaluate('s=>window.__ev(s)',JS.replace('REP','120'));b.close()
json.dump(d,open('/tmp/dz/w/pool.json','w'))
N=d['P11'];X=[r for r in d['out'] if r[2]!='noleg'];print(len(N),len(X),[r for r in d['out'] if r[2]=='noleg'])
W=np.array([r[3] for r in X]);mp=np.array([r[1] for r in X]);k=np.arange(len(X));tr=(k//6)%2==0;te=~tr;full=W.max(1)
lg=json.load(open('/tmp/dz/web/data.json'))['rk'];
def val(P,m):v=W[m][:,P].max(1);return np.where(v>0,v,.44).mean()
print('all Power 11s',round(full[te].mean()*100,2))
P=[]
for n in range(1,11):
    P.append(max((i for i in range(len(N)) if i not in P),key=lambda i:val(P+[i],tr)))
    imp=True
    while imp:
        imp=False
        for a in range(len(P)):
            c=max((i for i in range(len(N)) if i not in P),key=lambda i:val(P[:a]+[i]+P[a+1:],tr))
            if val(P[:a]+[c]+P[a+1:],tr)>val(P,tr)+1e-5:P[a]=c;imp=True
    print(n,[N[i] for i in P],'win a round %.2f'%(100*val(P,te)))
    if n in(5,6):
        for M in dict.fromkeys(mp):
            m=mp==M;v=W[m][:,P];print('  ',M,'full %.1f pool %.1f'%(100*full[m].mean(),100*np.where(v.max(1)>0,v.max(1),.44).mean()),sorted([(round(float((v.argmax(1)==j).mean()),2),N[P[j]]) for j in range(len(P))],reverse=True)[:3])
# what he actually plays in Ranked
import collections as C
H=json.load(open('/tmp/dz/w/ranked_history.json'))['games'];c=C.Counter(g['me'].title() for g in H);print(c.most_common(14))
mine=[N.index(n) for n,_ in c.most_common(20) if n in N][:6];print('his 6 most used',[N[i] for i in mine],round(100*val(mine,te),2))
