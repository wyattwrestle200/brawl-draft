import sys,time
from playwright.sync_api import sync_playwright
eng,wav=sys.argv[1],sys.argv[2]
MOCK='''navigator.mediaDevices||Object.defineProperty(navigator,"mediaDevices",{value:{}});window.__gum=0;const __g=async()=>{window.__gum++;const A=window.AudioContext||window.webkitAudioContext,c=window.__c||(window.__c=new A());await c.resume();const d=c.createMediaStreamDestination();const b=await c.decodeAudioData(await (await fetch("%s")).arrayBuffer());const s=c.createBufferSource();s.buffer=b;s.connect(d);s.start(c.currentTime+.3);return d.stream};try{navigator.mediaDevices.getUserMedia=__g}catch(e){}window.MediaDevices&&Object.defineProperty(MediaDevices.prototype,"getUserMedia",{value:__g,configurable:true,writable:true});Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:__g,configurable:true});'''%wav
with sync_playwright() as p:
    b=getattr(p,eng).launch(**({'args':['--autoplay-policy=no-user-gesture-required']} if eng=='chromium' else {}));d=p.devices['iPhone 14 Plus'];c=b.new_context(**({k:v for k,v in d.items() if k!='default_browser_type'}),service_workers='block');c.add_init_script(MOCK);g=c.new_page();er=[];g.on('pageerror',lambda e:er.append(str(e)));g.on('console',lambda m:m.type in('error','warning') and er.append(m.text[:200]))
    g.goto('http://127.0.0.1:8951/index.html');g.wait_for_timeout(5000);ev=lambda s:g.evaluate('s=>window.__ev(s)',s)
    print(eng,ev('JSON.stringify([!!DCT,DCT&&DCT.own,VIOS])'));t=time.time();g.tap('#vmic');last='';S0=''
    while time.time()-t<float(sys.argv[3]):
        x=g.inner_text('#vlog');s=ev('JSON.stringify([S.map,S.side,S.slot,S.phase,S.bans,S.picks])')+' '+g.inner_text('#vsug')
        if x!=last or s!=S0:print(round(time.time()-t,1),x[:110],'|',s);last=x;S0=s
        if time.time()-t>9 and time.time()-t<9.4:g.screenshot(path=f'/tmp/asr/{eng}.png')
        g.wait_for_timeout(150)
    print('von',ev('VON'),'gum',g.evaluate('__gum'),er[:6]);g.tap('#vmic');g.wait_for_timeout(500);print(ev('VON'));b.close()
