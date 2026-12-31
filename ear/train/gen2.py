import sys,random,json,numpy as np,os
sys.path.insert(0,'/tmp/asr');os.chdir('/tmp/asr')
from vocab import *;from fe import feats;import onnxruntime as o
from scipy.signal import resample_poly,butter,lfilter,fftconvolve
seed,n,out,eng=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]
R=random.Random(seed);rg=np.random.default_rng(seed)
if eng=='piper':
    from piper import PiperVoice,SynthesisConfig
    v=PiperVoice.load('vits-piper-en_US-libritts_r-medium/en_US-libritts_r-medium.onnx')
    def tts(t):
        c=list(v.synthesize(t,SynthesisConfig(speaker_id=R.randrange(904),length_scale=1/R.uniform(.85,1.3),noise_scale=R.uniform(.4,.9),noise_w_scale=R.uniform(.5,1))));return np.concatenate([x.audio_float_array for x in c]),c[0].sample_rate
elif eng=='vctk':
    import sherpa_onnx as so
    v=so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(vits=so.OfflineTtsVitsModelConfig(model='vits-vctk/vits-vctk.int8.onnx',lexicon='vits-vctk/lexicon.txt',tokens='vits-vctk/tokens.txt'),num_threads=1)))
    def tts(t):g=v.generate(t,sid=R.randrange(109),speed=R.uniform(.85,1.25));return np.array(g.samples,np.float32),g.sample_rate
else:
    from piper.phonemize_espeak import EspeakPhonemizer
    import unicodedata
    ph=EspeakPhonemizer();ks=o.InferenceSession('kokoro-en-v0_19/model.onnx');tk={}
    for l in open('kokoro-en-v0_19/tokens.txt',encoding='utf8'):
        a,b=l.rstrip('\n').rsplit(' ',1);tk[a if a else ' ']=int(b)
    vo=np.fromfile('kokoro-en-v0_19/voices.bin',np.float32).reshape(11,-1,1,256)
    def tts(t):
        s=R.randrange(11);p=''.join(''.join(q) for q in ph.phonemize('en-gb' if s>=7 else 'en-us',t));i=[0]+[tk[c] for c in p if c in tk]+[0]
        a=ks.run(None,{ks.get_inputs()[0].name:np.array([i],np.int64),ks.get_inputs()[1].name:vo[s][len(i)-2],ks.get_inputs()[2].name:np.array([R.uniform(.85,1.2)],np.float32)})[0];return a.reshape(-1),24000
WORDS=[l.split()[0] for l in open('vits-vctk/lexicon.txt',encoding='utf8') if l.split() and l.split()[0].isalpha()];COMMON="game broke bull back true sure see me bean pay for care tail sail rose sun sand shell bar friend cold cole pull ball bell bill mass mask next leg egg neck lock luck look mic mike rock rick wrong right left fight run push heal gem goal safe zone play player team win lose lost score super gadget star power hyper charge healing damage range bush wall water middle side lane map round match rank point points time minute hello please thanks today tomorrow food water phone music".split()
def filler():
    r=R.random()
    if r<.6:return R.choice(EVERY)
    if r<.85:return ' '.join(R.choice(COMMON) for _ in range(R.randint(1,5)))
    return ' '.join(R.choice(WORDS) for _ in range(R.randint(1,3)))
say=lambda x:R.choice(SAY.get(x,[x.lower()]))
ORD={1:["first"],2:["second"],3:["third"],4:["fourth"],5:["fifth"],6:["sixth","last"]}
def names(k):
    a=R.sample(NAMES,k);j=R.choice([", ",", "," "," and "]);return j.join(map(say,a)),a
def utt():
    r=R.random()
    if r<.27:t,a=names(1);return t,a
    if r<.40:t,a=names(R.choice([2,2,3]));return t,a
    if r<.53:t,a=names(R.choice([1,1,2,3]));return R.choice(["ban ","ban ","banned ","they banned ","we ban ","bans are "])+t,['#ban']+a
    if r<.66:t,a=names(R.choice([1,1,2]));return R.choice(["enemy ","enemy ","they picked ","enemy picked ","they have ","enemies are ","they took "])+t,['#enemy']+a
    if r<.75:t,a=names(R.choice([1,1,2]));return R.choice(["teammate ","my teammate picked ","my team has ","teammate picked ","our team picked ","we have "])+t,['#ally']+a
    if r<.80:t,a=names(1);return R.choice(["I pick ","I'm picking ","me ","I picked ","I'm playing "])+t,['#me']+a
    if r<.86:p=R.randint(1,6);w=R.choice(ORD[p]);return R.choice(["I'm %s pick","I'm %s","I am %s pick","I pick %s","%s pick"])%w,[f'#p{p}']
    if r<.905:m=R.choice(MAPS);return R.choice(["","","map is ","the map is "])+m.lower(),[m]
    if r<.94:c=R.choice([("undo","#undo"),("undo that","#undo"),("new draft","#new"),("start over","#new"),("lock it in","#lock"),("lock in","#lock"),("start picks","#picks"),("bans done","#picks")]);return c[0],[c[1]]
    f=filler()
    if r<.985:return f,['#unk']
    t,a=names(1);return f+", "+t,['#unk']+a
def reverb(x):
    L=int(R.uniform(.05,.35)*16000);h=rg.standard_normal(L)*np.exp(-np.arange(L)/(L/5));h[0]=R.uniform(4,20);y=fftconvolve(x,h/np.abs(h).max())[:len(x)+1600];return y/(np.abs(y).max()+1e-9)
bg=[]
def aug(x):
    x=x/(np.abs(x).max()+1e-9)
    bg.append(x[:32000]);len(bg)>40 and bg.pop(0)
    if R.random()<.5:x=reverb(x)
    if R.random()<.4:x=lfilter(*butter(1,[R.uniform(60,350)/8000,R.uniform(2800,7600)/8000],'band'),x)
    a,b=int(R.uniform(.15,.6)*16000),int(R.uniform(.2,.6)*16000);x=np.concatenate([np.zeros(a),x,np.zeros(b)]);s=np.sqrt(np.mean(x[np.abs(x)>.05*np.abs(x).max()]**2))+1e-9
    k=R.random();n=rg.standard_normal(len(x))
    if k<.6:n=lfilter(*butter(1,R.uniform(.03,.6)),n)
    elif k<.8:
        t=np.arange(len(x))/16000;n*=.2
        for _ in range(R.randint(2,8)):
            st=R.uniform(0,len(x)/16000);f=R.uniform(150,3000);n+=R.random()*np.sin(2*np.pi*(f*(t-st)+R.uniform(-800,800)*(t-st)**2))*np.exp(-np.maximum(t-st,0)*R.uniform(3,25))*(t>st)
    n=n/(n.std()+1e-9)*s*10**(-R.choice([40,30,25,20,15,10,6])/20);x=x+n
    if len(bg)>5 and R.random()<.2:
        z=np.resize(R.choice(bg[:-1]),len(x));x=x+z*R.uniform(.02,.12)
    if R.random()<.1:x=np.clip(x,-.5*np.abs(x).max(),.5*np.abs(x).max())
    return x
so1=o.SessionOptions();so1.intra_op_num_threads=1;S={L:o.InferenceSession(f'enc{L}.onnx',so1) for L in(11,)}
os.makedirs(out,exist_ok=True);E={11:[]};LN=[];Y=[];TX=[]
def flush(j):
    np.savez(f'{out}/{seed}_{j}.npz',e11=np.stack(E[11]).astype(np.float16),n=np.array(LN));json.dump([Y,TX],open(f'{out}/{seed}_{j}.json','w'));[E[k].clear() for k in E];LN.clear();Y.clear();TX.clear()
for i in range(n):
    try:
        t,y=utt();x,sr=tts(t+R.choice(['.','','!','?','.']))
        if len(x)<1500:continue
    except Exception as e:continue
    u=np.gcd(sr,16000);x=resample_poly(x,16000//u,sr//u).astype(float)
    for rep in range(2 if eng!='kokoro' else 1):
        z=aug(x)
        if rep==1:z=resample_poly(z,R.randint(92,109),100)   # pitch and speed together
        if len(z)>63000:continue
        F=feats(z);m=min(F.shape[1],400);X=np.zeros((1,80,400),np.float32);X[0,:,:m]=F[:,:m];d={'audio_signal':X,'length':np.array([m])}
        E[11].append(S[11].run(None,d)[0][0]);LN.append(m//4);Y.append([ID[q] for q in y]);TX.append(t)
    if len(Y)>=1000:flush(i)
if Y:flush(n)
