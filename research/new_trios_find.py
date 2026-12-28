import json,pickle,itertools as I,numpy as np,collections as C
d=json.load(open('me.json'));A,real,T,U,S,BR=pickle.load(open('p.pkl','rb'))
sg=lambda x:1/(1+np.exp(-x));h=d['h'];H=lambda x,z:0 if x==z else (h.get(x+'|'+z,0) if x<z else -h.get(z+'|'+x,0))
S=set(S)|{tuple(k.split('|')) for k in d['T']};own={o['n']:o for o in d['own']};bands=d['bands']
print('at P11',sum(o['l']==11 for o in d['own']),'P9+',sum(o['l']>=9 for o in d['own']))
P11=[o['n'] for o in d['own'] if o['l']==11];c=[tuple(sorted(t)) in S for t in I.combinations(P11,3)];print('trios from his Power 11s',len(c),'never seen',c.count(False))
# the real trios people brought, per trophy band (real opponents only)
who=json.load(open('duels_who.json'));F=C.defaultdict(list)
bd=lambda a:next(i for i in range(len(bands)-1) if a<bands[i+1])
for g in real:
    for c_,o in(('w','l'),('l','w')):F[bd(sum(g[c_+'t'])/3)].append((tuple(g[o]),tuple(g[o+'p'])))
lv={int(k):v for k,v in d['lv'].items()};nm=sorted(set(d['b']));ni={x:i for i,x in enumerate(nm)}
import random;random.seed(1);EN={}
for b in F:
    s=random.sample(F[b],min(4000,len(F[b])));s=[e for e in s if all(x in ni for x in e[0])];EN[b]=(np.array([[ni[x] for x in e[0]] for e in s]),np.array([sum(d['b'][x]-lv[p] for x,p in zip(*e)) for e in s]))
Hm=np.array([[H(x,z) for z in nm] for x in nm]);bv=np.array([d['b'][x] for x in nm])
def ev(t,b):
    e,s=EN[b];i=[ni[x] for x in t];z=d['u']+sum(d['b'][x]+own[x]['r']-own[x]['lvc'] for x in t)-s+Hm[i][:,e].sum((0,2));p=sg(z);q=np.array([d['F'][b]['q'].get(x,0) for x in nm]);top=np.argsort(-q)[:30]
    m=Hm[np.ix_(i,top)];col=m.mean(0);best=m.max(0)
    return dict(p=p.mean(),bad=np.sort(p)[:len(p)//10].mean(),fav=(p>.5).mean(),hole=col.min(),holeb=nm[top[col.argmin()]],ans=int((best>=.04).sum()),n30=30,uncov=[nm[top[k]] for k in np.where(m.max(0)<0)[0]])
for lo,hi in((0,499),(500,700),(700,1000),(1000,1500)):
    pool=[n for n,o in own.items() if lo<=o['t']<=hi and o['l']>=9 and n in ni];R=[]
    for t in I.combinations(pool,3):
        a=sum(own[x]['t'] for x in t)/3;b=bd(a);R.append((sum(own[x]['V'][b] for x in t)-d['F'][b]['opp']+d['u'],t,b))
    R.sort(reverse=True);new=[r for r in R if tuple(sorted(r[1])) not in S]
    print(f'\n== {lo}-{hi} pool {len(pool)} trios {len(R)} never seen {len(new)}; best overall',[(r[1],round(float(sg(r[0])),3),T.get(tuple(sorted(r[1])),0)) for r in R[:3]])
    X=[(r,ev(r[1],r[2])) for r in new[:150]]
    X.sort(key=lambda x:-(x[1]['p']+.5*(x[1]['bad'])+.15*x[1]['hole']))
    for r,e in X[:9]:print(r[1],[own[x]['t'] for x in r[1]],'rank among all',R.index(r)+1,'P',[own[x]['l'] for x in r[1]],{k:(round(float(v),3) if isinstance(v,(float,np.floating)) else v) for k,v in e.items()})
    e=ev(R[0][1],R[0][2]);print('  best seen for comparison',R[0][1],{k:(round(float(v),3) if isinstance(v,(float,np.floating)) else v) for k,v in e.items()})
