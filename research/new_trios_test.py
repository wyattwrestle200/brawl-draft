import pickle,random,numpy as np,scipy.sparse as sp,collections as C
from sklearn.linear_model import LogisticRegression as LR
A,real,T,U,S,BR=pickle.load(open('p.pkl','rb'))
real=[g for g in real if len(set(g['w']))==3 and len(set(g['l']))==3]
ix={};rr=[];cc=[];vv=[]
for i,g in enumerate(real):
    f=C.defaultdict(float)
    for c,s in(('w',1),('l',-1)):
        m=sum(g[c+'t'])/3;f['U',g[c+'o']]+=2*s;f['c','mean']+=s*m/500;f['c','low']+=s*min(m,600)/300;f['c','top']+=s*min(900,max(g[c+'t'])-m)/300;f['c','samp']+=s*((g['s']==c)-(len(g['s'])==1 and g['s']!=c))*.5
        for x,p in zip(g[c],g[c+'p']):f['c','pw']+=s*(p-9)/2;f['c','p11']+=s*(p>=11)*.5;f['B',x]+=s
    for x in g['w']:
        for z in g['l']:
            if x!=z:f[('H',)+tuple(sorted((x,z)))]+=.25*(1 if x<z else -1)
    for k,v in f.items():
        if v:rr.append(i);cc.append(ix.setdefault(k,len(ix)));vv.append(v)
X=sp.csr_matrix((vv,(rr,cc)),shape=(len(real),len(ix)));flip=lambda n:np.arange(n)%2==1
def fit(X,C_=.16):
    k=flip(X.shape[0]);return LR(C=C_,fit_intercept=False,max_iter=3000).fit(sp.diags(np.where(k,-1.,1.))@X,np.where(k,0,1)).coef_[0]
ppl=sorted({o for g in real for o in(g['wo'],g['lo'])});random.Random(0).shuffle(ppl);K=5;fo={p:i%K for i,p in enumerate(ppl)}
nB=len(BR);bi={x:i for i,x in enumerate(BR)};isH=np.array([k[0]=='H' for k in ix]);isB=np.array([k[0]=='B' for k in ix])
ks=list(ix);rows=[]
for f in range(K):
    te=np.array([fo[g['wo']]==f or fo[g['lo']]==f for g in real]);w=fit(X[~te]);H=np.zeros((nB,nB))
    for k,i in ix.items():
        if k[0]=='H':a,b=bi[k[1]],bi[k[2]];H[a,b]=w[i]*.25;H[b,a]=-H[a,b]
    # trios seen in games without any hidden player
    tr=C.defaultdict(set)
    for g in A:
        if fo.get(g['wo'])==f or fo.get(g['lo'])==f:continue
        for c in 'wl':tr[tuple(sorted(g[c]))].add(g[c+'o'])
    use=np.zeros(nB)
    for g in A:
        for c in 'wl':
            for x in g[c]:use[bi[x]]+=1
    q=use/use.sum();top=np.argsort(-q)[:40]
    xb,xh=X[te]@(w*isB),X[te]@(w*isH);rest=X[te]@w-xb-xh
    for j,i in enumerate(np.where(te)[0]):
        g=real[i];a=[bi[x] for x in g['w']];b=[bi[x] for x in g['l']];M=H[np.ix_(a,b)]
        cov=lambda t:H[np.ix_(t,top)]
        hole=lambda t:cov(t).mean(0).min();best=lambda t:(q[top]*cov(t).max(0)).sum()/q[top].sum()
        n=[len(tr.get(tuple(sorted(g[c])),())) for c in 'wl']
        # only the hidden player's own side tests the brawler part cleanly; keep both, as the shipped test does
        rows.append([rest[j],xb[j],xh[j],M.max(0).sum()-(-M).max(1).sum(),hole(a)-hole(b),best(a)-best(b),(n[0]==0)-(n[1]==0),np.log1p(n[0])-np.log1p(n[1]),n[0]==0,n[1]==0])
R=np.array(rows,float);np.save('rows.npy',R);print('hidden-player games',len(R),'with an unseen trio on one side',int((R[:,8]!=R[:,9]).sum()))
def reg(cols,D=R,names=None):
    Z=D[:,cols];sc=Z.std(0);Z=Z/sc;k=flip(len(Z));m=LR(C=1e6,fit_intercept=False).fit(np.where(k,-1,1)[:,None]*Z,np.where(k,0,1)).coef_[0];p=1/(1+np.exp(-Z@m));se=np.sqrt(np.diag(np.linalg.inv((Z*(p*(1-p))[:,None]).T@Z)));return [(round(a/s,2),'z%.1f'%(a/e)) for a,e,s in zip(m,se,sc)],round(-np.log(p).mean(),5)
N=['rest','brawlers','matchups','best answer','biggest hole','cover field','unseen trio','log count']
for c in([0],[0,1],[0,1,2],[0,1,2,3],[0,1,2,4],[0,1,2,5],[0,1,2,6],[0,1,2,7]):r,l=reg(c);print(l,dict(zip([N[i] for i in c],r)))
# unseen trios only: does the model still rank them?
one=R[(R[:,8]!=R[:,9])];print('games with exactly one unseen trio',reg([0,1,2],one))
s=np.where(one[:,8]==1,1,-1);m=np.array([a for a,_ in reg([0,1,2])[0]]);z=(one[:,:3]@m)*s;y=s>0;p=1/(1+np.exp(-z))
for lo,hi in((0,.4),(.4,.5),(.5,.6),(.6,1)):
    k=(p>=lo)&(p<hi);print('unseen trio said %.1f won %.1f n %d'%(100*p[k].mean(),100*y[k].mean(),k.sum()))
