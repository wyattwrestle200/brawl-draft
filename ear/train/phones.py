import warnings;warnings.filterwarnings('ignore')
import re,json,functools,unicodedata
from piper.phonemize_espeak import EspeakPhonemizer
E=EspeakPhonemizer()
# espeak IPA -> a small set of sounds; close vowels merged so accents matter less
MULTI=[("tʃ","C"),("dʒ","J"),("aɪ","Y"),("aʊ","W"),("ɔɪ","O"),("oʊ","o"),("əʊ","o"),("eɪ","e"),("ɑːɹ","aR"),("ɔːɹ","cR"),("oːɹ","cR"),("ɪɹ","iR"),("ɛɹ","ER"),("ʊɹ","uR"),("ɜː","R"),("ɚ","R"),("ɝ","R"),("iː","i"),("uː","u"),("ɑː","a"),("ɔː","c"),("aː","a"),("oː","c")]
ONE={"ɪ":"I","i":"i","ᵻ":"I","ɛ":"E","e":"e","æ":"A","a":"a","ɑ":"a","ɒ":"a","ʌ":"x","ə":"x","ɐ":"x","ʊ":"U","u":"u","ɔ":"c","o":"o","ɹ":"r","r":"r","ɾ":"t","ʔ":"t","θ":"T","ð":"D","ʃ":"S","ʒ":"Z","ŋ":"N","ɡ":"g","g":"g","j":"y","l":"l","ɫ":"l","x":"k","ɬ":"l","ɜ":"R"}
SET="_"+"iIEeAaxUucoRYWO"+"rwylmnNptkbdgfvTDszSZhCJ"
def norm(s):
    s=unicodedata.normalize("NFD",s);s=re.sub(r"[ˈˌ̩̃̃͡|,.!?;:\-–—'\"]","",s);o=""
    for a,b in MULTI:s=s.replace(a,"\0"+b+"\0")
    k=0
    for part in re.split("\0",s):
        if k%2:o+=part
        else:
            for c in part:o+=ONE.get(c,c if c in SET else "")
        k+=1
    o=re.sub(r"xl(?=l)","l",o);return re.sub(r"([ xR])R",r"\1R",o)
@functools.lru_cache(None)
def ph(t):return norm("".join("".join(q) for q in E.phonemize("en-us",t))).replace(" ","")
if __name__=="__main__":
    print(len(SET));from vocab import SAY,NAMES
    for n in NAMES:print(n,[ph(x) for x in SAY.get(n,[n.lower()])],end="; ")
    print([ph(x) for x in("ban brock and mandy","enemy piper","I'm third pick","teammate")])
