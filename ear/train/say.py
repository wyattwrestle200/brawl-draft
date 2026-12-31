import sys;sys.argv=['x','5','0','zz','kokoro'];src=open('/tmp/asr/gen2.py').read();exec(src[:src.index("WORDS=[")])
import soundfile as sf
L=[("the map is hard rock mine",1.3),("I'm third pick",1.3),("ban brock, mandy",1.0),("sandy",.9),("and we ban gale",1.2),("start picks",1.3),("enemy piper",1.2),("teammate gray",1.4),("I pick lou",1.4),("what do you want for dinner",1.2),("enemy spike and rosa",1.5)]
for v in(4,8):
    out=[np.zeros(24000)]
    R.randrange=lambda n,v=v:v
    for t,g in L:x,sr=tts(t+'.');out+=[x/np.abs(x).max()*.35,np.zeros(int(g*24000))]
    y=np.concatenate(out);y=y+np.random.default_rng(1).standard_normal(len(y))*.0012;sf.write(f'/tmp/asr/draft{v}.wav',y.astype(np.float32),24000);print(len(y)/24000)
