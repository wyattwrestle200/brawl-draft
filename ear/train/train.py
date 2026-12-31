import torch,torch.nn as nn,torch.nn.functional as F,numpy as np,json,glob,sys,random,time
sys.path.insert(0,'/tmp/asr');from vocab import V,ID,NAMES
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 2);torch.manual_seed(1)
def load(ds):
    E=[];N=[];Y=[];T=[]
    for d in ds:
        for f in sorted(glob.glob(f'/tmp/asr/{d}/*.npz')):
            z=np.load(f);y,t=json.load(open(f[:-3]+'json'));E.append(z['e11']);N.append(z['n']);Y+=y;T+=t
    return torch.from_numpy(np.concatenate(E)),torch.from_numpy(np.concatenate(N)).long().clamp(max=100),Y,T
class Head(nn.Module):
    def __init__(s,nv):
        super().__init__();s.n=nn.LayerNorm(176);s.i=nn.Linear(176,256);s.c=nn.ModuleList(nn.Conv1d(256,256,5,padding=2*d,dilation=d) for d in(1,2,4));s.o=nn.Linear(256,nv);s.d=nn.Dropout(.25)
    def forward(s,x):
        h=s.d(F.relu(s.i(s.n(x)))).transpose(1,2)
        for c in s.c:h=h+s.d(F.relu(c(h)))
        return s.o(h.transpose(1,2)).log_softmax(-1)
def greedy(L,n):
    out=[]
    for l,k in zip(L.argmax(-1).tolist(),n.tolist()):
        p=-1;o=[]
        for a in l[:k]:
            if a!=p and a:o.append(a)
            p=a
        out.append(o)
    return out
def ev(m,D,show=0):
    m.eval();X,N,Y,T=D;H=[]
    with torch.no_grad():
        for i in range(0,len(Y),256):H+=greedy(m(X[i:i+256].float()),N[i:i+256])
    nn_=len(NAMES);isn=lambda a:1<=a<=nn_
    ex=sum(h==y for h,y in zip(H,Y))/len(Y);tot=hit=ins=0;fa=[0,0]
    for h,y in zip(H,Y):
        a=[v for v in y if isn(v)];b=[v for v in h if isn(v)];tot+=len(a);r=list(b)
        for v in a:
            if v in r:hit+=1;r.remove(v)
        ins+=len(r)
        if y==[ID['#unk']]:fa[1]+=1;fa[0]+=bool(b)
    if show:
        bad=[(t,[V[v] for v in y],[V[v] for v in h]) for t,h,y in zip(T,H,Y) if h!=y];random.Random(0).shuffle(bad);[print('  ',b) for b in bad[:show]]
    return dict(exact=round(ex,3),names_right=round(hit/tot,3),wrong_names=round(ins/tot,3),false_alarm=f'{fa[0]}/{fa[1]}')
if __name__=='__main__':
    ep=int(sys.argv[1]);tr=load([d for d in('trp','trv') if __import__('glob').glob('/tmp/asr/'+d+'/*.npz')]);te=load(['tek']);print(len(tr[2]),len(te[2]))
    X,N,Y,T=tr;m=Head(len(V));print(sum(p.numel() for p in m.parameters())/1e6,'M');st=max(1,len(Y)//64)*ep;op=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(op,3e-3,total_steps=st+1,pct_start=.1)
    for e in range(ep):
        m.train();p=torch.randperm(len(Y));L=0;t0=time.time()
        for i in range(0,len(Y)-63,64):
            j=p[i:i+64];x=X[j].float();x=x+torch.randn_like(x)*.3
            for q in range(len(j)):
                if random.random()<.4:a=random.randrange(0,90);x[q,a:a+random.randrange(1,5)]=0
            y=[Y[k] for k in j.tolist()];l=F.ctc_loss(m(x).transpose(0,1),torch.tensor(sum(y,[])),N[j],torch.tensor([len(k) for k in y]),zero_infinity=True);op.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);op.step();sch.step();L+=l.item()
        if e%4==3 or e==ep-1:print(e,round(L/(len(Y)//64),3),round(time.time()-t0,1),'s',ev(m,te),flush=True)
    print(ev(m,te,25));torch.save(m.state_dict(),'/tmp/asr/head.pt');s=m.state_dict()
    np.savez('/tmp/asr/head.npz',n_w=s['n.weight'],n_b=s['n.bias'],in_w=s['i.weight'],in_b=s['i.bias'],**{f'c{i}_w':s[f'c.{i}.weight'] for i in range(3)},**{f'c{i}_b':s[f'c.{i}.bias'] for i in range(3)},out_w=s['o.weight'],out_b=s['o.bias'])
