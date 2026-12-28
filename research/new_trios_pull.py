from playwright.sync_api import sync_playwright
import json
with sync_playwright() as p:
    b=p.chromium.launch();g=b.new_context(service_workers='block').new_page();g.goto('http://127.0.0.1:8941/index.html');g.wait_for_timeout(7000)
    r=g.evaluate('s=>window.__ev(s)','''(()=>{const now=Date.now(),ev=((S.ev&&S.ev.list)||[]).filter(e=>/^duels$/i.test(e.mode)),live=ev.filter(e=>apiTime(e.end)>now)[0],mp=live?live.map:Object.keys(DZ.maps)[0],me=dzMe(),O=names().filter(n=>ent(n).o);
    return{ev,mp,maps:Object.fromEntries(Object.entries(DZ.maps).map(([k,v])=>[k,v.n])),u:me.u,nd:me.n,w:me.w,R:me.R,T:me.T,bands:DZ.bands,lv:DZ.lv,own:O.map(n=>({n,l:ent(n).l,t:nowOf(n).t,V:DZ.bands.slice(1).map((_,b)=>dzVal(n,mp,b)),b:dzB(n,mp),r:me.R[n]?2*me.R[n][2]/(me.R[n][3]+25):0,lvc:dzLv(n)})),F:DZ.bands.slice(1).map((_,b)=>dzField(mp,b)),bot:DZ.botwin,h:DZ.h,b:DZ.b,top:[dzTop([600,600,600])],best:DZR.map(([a,c])=>[a,c,dzTrios(mp,a,c,[]).list.map(o=>[o.n,o.p])])}})()''')
    json.dump(r,open('/tmp/dz/w/me.json','w'));print(r['ev'],r['mp'],r['maps'],r['u'],r['nd'],r['w'],r['T']);print(r['best']);b.close()
