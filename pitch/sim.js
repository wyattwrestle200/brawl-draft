/* One player strafing left and right while straight shots come down the lane. Distances in tiles, time in seconds.
   Same code runs the demo and the numbers in the text. */
const G={v:2.4,D:7,s:9,r:.55,wall:3};                      // walk speed, shot distance, shot speed, half width that still hits
const KIND={
 human:{see:0,resp:.7,right:.8,rt:()=>.27*Math.exp(.22*gauss())},          // honest: never receives anything to react to on a fake shot
 pro:{see:0,resp:.95,right:.95,rt:()=>.21*Math.exp(.16*gauss())},          // honest, very fast hands
 hack:{see:1,resp:.98,right:1,rt:()=>.07+.01*Math.random()},               // dodge hack at full power
 careful:{see:1,resp:.8,right:1,rt:()=>.24*Math.exp(.2*gauss())},          // same hack, slowed down to look human
 screen:{see:0,resp:.98,right:1,rt:()=>.09+.04*Math.random()},            // watches the picture: sees real shots only, reacts after it has read a frame or two
 screenslow:{see:0,resp:.8,right:1,rt:()=>.24*Math.exp(.2*gauss())},      // same, slowed down to look human
 part:{see:1,resp:.35,right:1,rt:()=>.24*Math.exp(.2*gauss())}};           // only helps on about one shot in three
let rnd=Math.random;function gauss(){return Math.sqrt(-2*Math.log(1-rnd()))*Math.cos(6.283185*rnd())}
const mkP=k=>({k,x:0,d:1,hold:0,shots:[],n:0});
/* fire at where the player will be if they simply keep going */
function fire(p,fake,t){const T=G.D/G.s,K=KIND[p.k],X=Math.max(-G.wall,Math.min(G.wall,p.x+p.d*G.v*T));const s={x:X,x0:X*.4,t,T,fake,at:null,done:0};
 if((!fake||K.see)&&rnd()<K.resp){s.at=t+K.rt();s.right=rnd()<K.right}p.shots.push(s);return s}
function step(p,t,dt){
 for(const s of p.shots)if(s.at!=null&&!s.go&&t>=s.at&&t<s.t+s.T){s.go=1;const left=s.t+s.T-t,stay=Math.abs(p.x+p.d*G.v*left-s.x)>=G.r+.15;
  if(!stay||!s.right){let d=p.x>=s.x?1:-1;if(Math.abs(s.x+d*G.r)>G.wall-.1)d=-d;if(!s.right)d=-d;p.d=d}p.hold=s.t+s.T;s.rt=t-s.t}
 if(t>p.hold&&rnd()<1.3*dt)p.d=[-1,0,1][Math.floor(rnd()*3)];
 p.x+=p.d*G.v*dt;if(Math.abs(p.x)>G.wall){p.x=Math.sign(p.x)*G.wall;if(t>p.hold)p.d=-p.d}
 const out=[];for(const s of p.shots)if(!s.done&&t>=s.t+s.T){s.done=1;s.clear=Math.abs(p.x-s.x)>=G.r;out.push(s)}
 if(p.shots.length>12)p.shots=p.shots.filter(s=>!s.done||t-s.t<2);return out}
if(typeof module!=="undefined")module.exports={G,KIND,mkP,fire,step,gauss};
