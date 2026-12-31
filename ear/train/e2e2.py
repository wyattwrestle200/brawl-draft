import sys,time
from playwright.sync_api import sync_playwright
eng,wav=sys.argv[1],sys.argv[2]
MOCK='''navigator.mediaDevices||Object.defineProperty(navigator,"mediaDevices",{value:{}});window.__gum=0;const __g=async()=>{window.__gum++;const A=window.AudioContext||window.webkitAudioContext,c=window.__c||(window.__c=new A());await c.resume();const d=c.createMediaStreamDestination();const b=await c.decodeAudioData(await (await fetch("%s")).arrayBuffer());const s=c.createBufferSource();s.buffer=b;s.connect(d);s.start(c.currentTime+.3);return d.stream};try{navigator.mediaDevices.getUserMedia=__g}catch(e){}window.MediaDevices&&Object.defineProperty(MediaDevices.prototype,"getUserMedia",{value:__g,configurable:true,writable:true});Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:__g,configurable:true});'''%wav
with sync_playwright() as p:
    b=getattr(p,eng).launch(**({'args':['--autoplay-policy=no-user-gesture-required']} if eng=='chromium' else {}));d=p.devices['iPhone 14 Plus'];c=b.new_context(**({k:v for k,v in d.items() if k!='default_browser_type'}),service_workers='block');c.add_init_script(MOCK);g=c.new_page();er=[];g.on('pageerror',lambda e:er.append(str(e)));g.on('console',lambda m:m.type in('error','warning') and er.append(m.text[:200]))
    g.goto('http://127.0.0.1:8951/index.html');g.wait_for_timeout(5000);ev=lambda s:g.evaluate('s=>window.__ev(s)',s)
    R=lambda:ev('JSON.stringify([S.map,S.phase,S.bans,S.picks])')
    log=lambda *a:print(eng,*a,'|',g.inner_text('#vlog')[:120])
    # 1. off and on again, five times: does it still hear?
    for k in range(5):
        ev('S.bans=[];S.phase="ban";S.picks=["","","","","",""];S.view="setup";all()');g.tap('#vmic');g.wait_for_timeout(13500);on=ev('VON');g.tap('#vmic');g.wait_for_timeout(600);log('listen',k+1,on,ev('S.bans.join()'),'off',not ev('VON'))
    # 2. switch apps and come back
    ev('S.bans=[];S.phase="ban";all()');g.tap('#vmic');g.wait_for_timeout(1500);n=g.evaluate('__gum')
    g.evaluate('Object.defineProperty(document,"hidden",{value:true,configurable:true});document.dispatchEvent(new Event("visibilitychange"))');g.wait_for_timeout(1500);log('hidden')
    g.evaluate('Object.defineProperty(document,"hidden",{value:false,configurable:true});document.dispatchEvent(new Event("visibilitychange"))');g.wait_for_timeout(13500);log('back, mics opened',g.evaluate('__gum')-n,ev('VON'),ev('S.bans.join()'))
    # 3. mic dies while listening
    n=g.evaluate('__gum');g.evaluate('window.__c.suspend()');g.wait_for_timeout(9000);log('silent mic reopened',g.evaluate('__gum')-n,ev('VON'));g.tap('#vmic') if ev('VON') else 0;g.wait_for_timeout(400)
    # 4. blocked
    g.evaluate('(()=>{const f=async()=>{const e=new Error("no");e.name="NotAllowedError";throw e};if(window.MediaDevices)MediaDevices.prototype.getUserMedia=f;navigator.mediaDevices.getUserMedia=f})()');g.tap('#vmic');g.wait_for_timeout(800);log('blocked',ev('VON'));print(g.inner_text('#vlog'))
    print(er[:6],g.evaluate('document.documentElement.scrollWidth'));b.close()
