import json,pickle,collections as C,numpy as np
from math import comb
from patch_watch import names
nm=names();who=json.load(open('duels_who.json'));G=json.load(open('duels_big.json'));read,gone=who['read'],who['gone']
A=[]
for g in G.values():
    if g['wo']==g['lo'] or any(not isinstance(x,int) for c in('wt','lt','wp','lp') for x in g[c]) or len(g['w'])!=3 or len(g['l'])!=3:continue
    g['w'],g['l']=[nm(x) for x in g['w']],[nm(x) for x in g['l']];A.append(g)
A.sort(key=lambda g:g['t']);print(len(A),A[0]['t'],A[-1]['t'],A[0])
T=C.Counter();U=C.defaultdict(set)
for g in A:
    for c in 'wl':
        k=tuple(sorted(g[c]));T[k]+=1;U[k].add(g[c+'o'])
B=sorted({x for k in T for x in k});print('brawlers',len(B),'possible trios',comb(len(B),3),'seen',sum(len(set(k))==3 for k in T),'seen by 1 player only',sum(len(v)==1 for v in U.values()))
S=set(T)
for f in('collected_trophy.json','peer_ladder.json'):
    n=0
    for g in json.load(open(f)).values():
        if g.get('m')=='duels':
            for c in 'wl':
                if len(g[c])==3:S.add(tuple(sorted(nm(x) for x in g[c])));n+=1
    print(f,n,'seen now',len(S))
real=[g for g in A if g['wo'] in read and g['lo'] in read];print('real',len(real))
print('most common',T.most_common(8))
pickle.dump((A,real,T,{k:len(v) for k,v in U.items()},S,B),open('p.pkl','wb'))
D=json.load(open('data.json'));me=D['me'];print({k:str(v)[:300] for k,v in me.items()})
