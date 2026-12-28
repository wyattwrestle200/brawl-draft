/* Reaction clock: did the player start moving out of the shot's path within 150 ms of it being fired? Honest players do that by luck too, because they change
   direction all the time, so that rate is measured, not assumed. */
const {KIND,G,mkP,fire,step}=require("./sim.js");
function rate(k,n){const p=mkP(k);let t=0,nx=1,c=0,e=0,w=[];while(c<n){if(t>=nx){const s=fire(p,false,t);w.push({s,d:p.d,x:p.x});nx=t+1.6+Math.random()*1.5}step(p,t,.01);t+=.01;
 for(const q of w)if(!q.f&&t>=q.s.t+.15){q.f=1;const T=q.s.T-.15,hit=Math.abs(q.x+q.d*G.v*q.s.T-q.s.x)<G.r;if(hit){c++;if(p.d!==q.d&&Math.abs(p.x+p.d*G.v*T-q.s.x)>=G.r)e++}}w=w.filter(q=>!q.f)}return e/n}
const P={};for(const k in KIND){P[k]=rate(k,60000);console.log(k,(100*P[k]).toFixed(1)+"% moved out of the way within 150 ms")}
const p0=Math.max(P.human,P.pro,P.screenslow)+.04,p1=.75,W=Math.log(p1/p0),L=Math.log((1-p1)/(1-p0)),T=Math.log(1e6);console.log("p0",p0.toFixed(3));
for(const k in P){const N=/human|pro/.test(k)?400000:20000,PM=20;let c=[0,0,0,0];for(let i=0;i<N;i++){let l=0;for(let n=1;n<=400;n++){l+=Math.random()<P[k]?W:L;if(l>=T){[1,2,5,20].forEach((m,j)=>{if(n<=m*PM)c[j]++});break}}}console.log(k,"flagged by 1/2/5/20 matches (20 dodgeable shots each):",c.map(x=>(100*x/N).toFixed(1)).join(" "))}
