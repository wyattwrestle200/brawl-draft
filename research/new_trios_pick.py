import io,contextlib
src=open('find.py').read().split('for lo,hi in((0,499)')[0]
with contextlib.redirect_stdout(io.StringIO()):exec(src)
P=[n for n in P11 if n in ni];X=[]
for t in I.combinations(P,3):
    if tuple(sorted(t)) in S:continue
    b=bd(sum(own[x]['t'] for x in t)/3);X.append((sum(own[x]['V'][b] for x in t)-d['F'][b]['opp']+d['u'],t,b))
X.sort(reverse=True);Y=[(x,ev(x[1],x[2])) for x in X[:900]];Y=[y for y in Y if not y[1]['uncov']]
print('any trophies, no uncovered enemy:');[print(x[1],[own[k]['t'] for k in x[1]],{k:(round(float(v),3) if not isinstance(v,(str,list,int)) else v) for k,v in e.items()}) for x,e in sorted(Y,key=lambda y:-y[1]['p'])[:10]]
def show(t):
    b=bd(sum(own[x]['t'] for x in t)/3);e=ev(t,b);q=d['F'][b]['q'];top=sorted(q,key=lambda z:-q[z])[:30];tot=sum(own[x]['V'][b] for x in t)-d['F'][b]['opp']+d['u']
    print('\n',t,'with bots %.3f'%(d['F'][b]['bot']*d['bot']+(1-d['F'][b]['bot'])*sg(tot)),'real %.3f fav %.3f worst tenth %.3f'%(e['p'],e['fav'],e['bad']),'bots',d['F'][b]['bot'],'uncov',e['uncov'],'holes',sorted([(round(float(np.mean([H(x,z) for x in t])),3),z) for z in top])[:4])
    for x in t:print('  ',x,'P',own[x]['l'],own[x]['t'],'strength %.2f'%d['b'][x],'record adj %.2f'%own[x]['r'],d['R'].get(x),'good into',[(z,round(H(x,z),2),round(3*q[z],2)) for z in sorted(top,key=lambda z:-q[z]*H(x,z))[:5]],'bad into',[(z,round(H(x,z),2)) for z in sorted(top,key=lambda z:q[z]*H(x,z))[:3]])
for t in(('Angelo','Charlie','Pearl'),('Charlie','Griff','Pearl'),('Gus','Tara','Vince'),('Carl','Gus','Tara'),('Janet','Rey','Sirius'),('Brock','Hank','Lou'),('Bull','Byron','Lou')):show(t);print('   seen?',tuple(sorted(t)) in S)
# are model-picked unseen trios as good as said? top tenth by brawler part, unseen on one side
R=np.load('rows.npy');o=R[R[:,8]!=R[:,9]];s=np.where(o[:,8]==1,1,-1);a=(o[:,1]+o[:,2])*s;z=(o[:,0]*1.01+.96*o[:,1]+.69*o[:,2])*s;y=s>0;p=sg(z)
for c in(90,97):k=a>=np.percentile(a,c);print('unseen trios, best %d%% by brawlers: said %.1f won %.1f n %d'%(100-c,100*p[k].mean(),100*y[k].mean(),k.sum()))
