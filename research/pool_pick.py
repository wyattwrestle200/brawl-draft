import json,numpy as np
d=json.load(open('/tmp/kit/pool.json'));N=d['P11'];X=[r for r in d['out'] if r[2]!='noleg'];W=np.array([r[3] for r in X]);mp=np.array([r[1] for r in X]);W=np.where(W>0,W,.0);k=np.arange(len(X));tr=(k//6)%2==0
a=np.nanmean(np.where(W>0,W,np.nan),0);o=np.argsort(-a);print([(N[i],round(100*a[i],1)) for i in o[:14]])
v=lambda P,m:np.where((x:=W[m][:,P].max(1))>0,x,.44).mean()
print('all',100*W[~tr].max(1).mean());old=[N.index(x) for x in('Hank','Lou','Mr. P','Bibi','Edgar','Najia')];print('old six',100*v(old,~tr))
best=None
for st in range(6):
    rng=np.random.default_rng(st);P=list(o[rng.permutation(10)[:6]]) if st else []
    while len(P)<6:P.append(max((i for i in range(len(N)) if i not in P),key=lambda i:v(P+[i],tr)))
    imp=True
    while imp:
        imp=False
        for q in range(6):
            c=max((i for i in range(len(N)) if i not in P),key=lambda i:v(P[:q]+[i]+P[q+1:],tr))
            if v(P[:q]+[c]+P[q+1:],tr)>v(P,tr)+1e-5:P[q]=c;imp=True
    print([N[i] for i in P],100*v(P,tr),100*v(P,~tr))
top=W.argmax(1);import collections as C;print('best pick share',[(N[i],round(100*n/len(W),1)) for i,n in C.Counter(top).most_common(16)])
