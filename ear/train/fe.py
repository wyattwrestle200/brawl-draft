import numpy as np
# NeMo log-mel: 16 kHz, 25/10 ms, hann, preemphasis .97, 512 fft, 80 slaney mels, per-feature normalisation
def melfb(sr=16000,nfft=512,nm=80,fmin=0,fmax=8000):
    f=lambda m:np.where(m<15,m*200/3,1000*np.exp(np.log(6.4)/27*(m-15)));h=lambda z:np.where(z<1000,z*3/200,15+np.log(np.maximum(z,1)/1000)*27/np.log(6.4))
    p=f(np.linspace(h(np.array(float(fmin))),h(np.array(float(fmax))),nm+2));b=np.arange(nfft//2+1)*sr/nfft;W=np.zeros((nm,len(b)))
    for i in range(nm):
        l,c,r=p[i:i+3];W[i]=np.maximum(0,np.minimum((b-l)/(c-l),(r-b)/(r-c)))*2/(r-l)
    return W
FB=melfb();WIN=np.hanning(400)
def feats(x):
    x=np.concatenate([x[:1],x[1:]-.97*x[:-1]]);x=np.pad(x,256,mode='reflect');n=1+(len(x)-512)//160;w=np.zeros(512);w[56:456]=WIN
    F=np.stack([x[i*160:i*160+512]*w for i in range(n)]);P=np.abs(np.fft.rfft(F,512))**2
    L=np.log(P@FB.T+2**-24);return ((L-L.mean(0))/(L.std(0,ddof=1)+1e-5)).T.astype(np.float32)
