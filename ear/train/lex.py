import json,sys;sys.path.insert(0,'/tmp/asr')
from vocab import *;from phones import ph,SET
W={}
def add(k,texts):
    for t in texts:
        p=ph(t)
        if len(p)>=2 or k in('#me',):W.setdefault(k,[]);p in W[k] or W[k].append(p)
EXTRA={"Bo":["boh"],"Lou":["looo"],"8-Bit":["8 bit","ate bit"],"R-T":["R T"],"El Primo":["primo"],"Larry & Lawrie":["larry","lawrie"],"Najia":["najja","na jee a","nadja"],"Kaze":["kaze","kazay","kah zeh"],"Mico":["my co","mickoh"],"Meeple":["meeples"],"Jae-yong":["jay yong","jay yung","jae yong","jay young"],"Angelo":["angelo"],"Mina":["mina"],"Lumi":["lumi"],"Finx":["finx"],"Glowy":["glowie"],"Juju":["juju"],"Shade":["shade"],"Alli":["ally"],"Damian":["damien"],"Rosa":["rosa"],"Colette":["collette","coal ette"],"Leon":["leeon","lee ahn"],"Byron":["byron","biron"],"Dynamike":["mike","dynamite mike"],"Darryl":["daryl"],"Melodie":["melodee"],"Stu":["stoo"],"Thunder Frogs":["thunder frog","frogs"],"Starr Nova":["starr nova","nova"],"Sirius":["serious"],"Cordelius":["cordelius"],"Barley":["barley"],"Piper":["piper"],"Bea":["bea"],"Emz":["m z","emmz"],"Grom":["grom","grahm"],"Tara":["tarah"],"Nani":["nani","nonny"],"Gigi":["gigi","jee jee","ghee ghee"],"Kenji":["kenji"],"Ollie":["olly"],"Moe":["moe"],"Doug":["dug"],"Ruffs":["ruffs"],"Rico":["rico"],"Nita":["nita"],"Poco":["poco"]}
for n in NAMES:add(n,SAY.get(n,[n.lower()])+EXTRA.get(n,[])+[n.lower().replace('&','and')])
for m in MAPS:add(m,[m.lower()])
for k,m in {"Belle's Rock":["bells rock"],"Pinball Dreams":["pinball"],"Kaboom Canyon":["kaboom"],"Double Swoosh":["swoosh"],"Triple Dribble":["dribble"],"Dueling Beetles":["beetles"],"Flaring Phoenix":["phoenix"],"New Horizons":["horizons"],"Parallel Plays":["parallel"],"Sneaky Fields":["sneaky"]}.items():add(k,m)
add('#ban',["ban","banned","bans","banning","they banned","we ban"]);add('#enemy',["enemy","enemies","they picked","they have","they took","the enemy","opponent","enemy picked"]);add('#ally',["teammate","my teammate","my team","our team","teammates","we picked","we have","teammate picked"]);add('#me',["I pick","I'm picking","I picked","my pick","I'm playing","I'll pick"])
for p,o in {1:["first"],2:["second"],3:["third"],4:["fourth"],5:["fifth"],6:["sixth","last"]}.items():add(f'#p{p}',[f % q for q in o for f in("I'm %s pick","I'm %s","I am %s","I am %s pick","I pick %s","%s pick")])
add('#undo',["undo","undo that"]);add('#new',["new draft","start over"]);add('#lock',["lock it in","lock in"]);add('#picks',["start picks","bans done","done banning"])
json.dump({"phones":SET,"words":W},open('/tmp/asr/lex.json','w'),separators=(',',':'),ensure_ascii=False);print(len(W),sum(map(len,W.values())));print({k:W[k] for k in('Bo','Bea','Kaze','#ban','#enemy','#p1','#ally')})
from collections import defaultdict
d=defaultdict(set);[d[p].add(k) for k,v in W.items() for p in v];print({p:k for p,k in d.items() if len(k)>1})
