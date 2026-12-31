import sys;sys.argv=[sys.argv[0]]+sys.argv[1:]
import torch,torch.nn as nn,torch.nn.functional as F,numpy as np,json,glob,random,time,re
sys.path.insert(0,'/tmp/asr');from train import Head;from phones import ph,SET
from vocab import V
torch.set_num_threads(int(sys.argv[2]));torch.manual_seed(1);P={c:i for i,c in enumerate(SET)}
LEX={l.split()[0] for l in open('/tmp/asr/vits-vctk/lexicon.txt',encoding='utf8') if l.split()}
def load(d,vc=False):
    E=[];N=[];Y=[];T=[];W=[]
    for f in sorted(glob.glob(f'/tmp/asr/{d}/*.npz')):
        try:z=np.load(f);y,t=json.load(open(f[:-3]+'json'))
        except Exception:continue
        E.append(z['e11']);N.append(z['n']);W+=y;T+=t
    if not E:return None
    X=torch.from_numpy(np.concatenate(E));N=torch.from_numpy(np.concatenate(N)).long().clamp(max=100);Y=[[P[c] for c in ph(t)] for t in T]
    k=[i for i in range(len(T)) if 0<len(Y[i])<=int(N[i]) and (not vc or all(w in LEX for w in re.findall(r"[a-z']+",T[i].lower())))]
    return X[k],N[k],[Y[i] for i in k],[T[i] for i in k],[W[i] for i in k]
def per(m,D):
    from difflib import SequenceMatcher
    m.eval();e=t=0
    with torch.no_grad():
        L=torch.cat([m(D[0][i:i+128].float()) for i in range(0,len(D[2]),128)])
    for l,n,y in zip(L.argmax(-1).tolist(),D[1].tolist(),D[2]):
        p=-1;o=[]
        for a in l[:n]:
            if a!=p and a:o.append(a)
            p=a
        d=list(range(len(y)+1))
        for i,a in enumerate(o,1):
            q=d[0];d[0]=i
            for j,b in enumerate(y,1):q,d[j]=d[j],min(d[j]+1,d[j-1]+1,q+(a!=b))
        e+=d[-1];t+=len(y)
    return e/t,L
def save(m,te):
    e,L=per(m,te);s=m.state_dict();torch.save(s,'/tmp/asr/head.pt')
    np.savez('/tmp/asr/head.npz',n_w=s['n.weight'],n_b=s['n.bias'],in_w=s['i.weight'],in_b=s['i.bias'],**{f'c{i}_w':s[f'c.{i}.weight'] for i in range(3)},**{f'c{i}_b':s[f'c.{i}.bias'] for i in range(3)},out_w=s['o.weight'],out_b=s['o.bias'])
    json.dump([dict(n=int(n),t=t,y=[V[v] for v in w],l=[[round(v,2) for v in r] for r in l[:n].tolist()]) for l,n,t,w in zip(L,te[1],te[3],te[4])],open('/tmp/asr/tek.json','w'))

if __name__=='__main__':
    ep=int(sys.argv[1]);A=[a for a in(load('trp'),load('trv',True)) if a];te=load('tek');X=torch.cat([a[0] for a in A]);N=torch.cat([a[1] for a in A]);Y=sum((a[2] for a in A),[]);print(len(Y),len(te[2]),flush=True)
    m=Head(len(SET));BS=48;st=(len(Y)//BS)*ep;op=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(op,3e-3,total_steps=st+1,pct_start=.1)
    for e in range(ep):
        m.train();p=torch.randperm(len(Y));L=0;t0=time.time()
        for i in range(0,len(Y)-BS+1,BS):
            j=p[i:i+BS];mx=int(N[j].max());x=X[j,:mx].float();x=x+torch.randn_like(x)*.3;y=[Y[k] for k in j.tolist()]
            l=F.ctc_loss(m(x).transpose(0,1),torch.tensor(sum(y,[])),N[j],torch.tensor([len(k) for k in y]),zero_infinity=True);op.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);op.step();sch.step();L+=l.item()
        print(e,round(L/(len(Y)//BS),3),'phone error on new voices',round(per(m,te)[0],3),round(time.time()-t0),'s',flush=True)
        save(m,te)
