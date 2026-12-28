import json,numpy as np,collections as C
exec(open('pool.py').read().split("with sync_playwright()")[0])
d=json.load(open('pool.json'));N=d['P11'];X=d['out'];W=np.array([r[3] for r in X]);mp=np.array([r[1] for r in X]);md=np.array([r[0] for r in X]);W=np.where(W>0,W,np.nan)
a=np.nanmean(W,0);o=np.argsort(-a);print('average pick value',[(N[i],round(100*a[i],1)) for i in o[:14]],{n:(round(100*a[N.index(n)],1),int(np.where(o==N.index(n))[0][0])+1) for n in('Vince','Fang','Edgar','Najia','Bibi','Surge','Rico')})
with sync_playwright() as p:
    b=p.chromium.launch();g=b.new_context(service_workers='block').new_page();g.goto('http://127.0.0.1:8941/index.html');g.wait_for_timeout(7000)
    q=g.evaluate('s=>window.__ev(s)',JS.replace('REP','60').replace('(()=>{let s=12345','(()=>{const RK0=RK;RK=null;S.ovr={};let s=12345').replace('(RK.games||[]).length','0').replace('return{P11','RK=RK0;return{P11'))
    r=g.evaluate('s=>window.__ev(s)','JSON.stringify(names().filter(n=>ent(n).o&&ent(n).l>=11).map(n=>{S.md="KO";S.map="Out in the Open";const m=myRec(n,S.map);return[n,m&&m.rw,m&&m.rg,m&&m.lw,m&&m.lg,m&&+(100*m.adj/4).toFixed(1)]}).filter(x=>["Hank","Lou","Mr. P","Bibi","Edgar","Najia","Vince","Fang"].includes(x[0])))');print(r);b.close()
V=np.array([x[3] for x in q['out']]);V=np.where(V>0,V,np.nan);n6=[N.index(n) for n in('Hank','Lou','Mr. P','Bibi','Edgar','Najia')];u6=[N.index(n) for n in('Vince','Mr. P','Edgar','Lou','Najia','Fang')]
v=lambda V,P:100*np.nanmean(np.where(np.isnan(np.nanmax(V[:,P],1)),.44,np.nanmax(V[:,P],1)))
print('without his own record: all %.2f new six %.2f his six %.2f'%(100*np.nanmax(V,1).mean(),v(V,n6),v(V,u6)));a=np.nanmean(V,0);o=np.argsort(-a);print([(N[i],round(100*a[i],1)) for i in o[:10]])
for M in dict.fromkeys(mp):
    m=mp==M;av=np.nanmean(W[m][:,n6],0);z=np.argsort(-av);print(M,[(N[n6[i]],round(100*av[i],1)) for i in z[:3]])
