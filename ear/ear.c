/* ear.c - hears brawler names on the phone itself (built to tool/pwa/ear.wasm by build_ear.sh).
   16 kHz sound -> log-mel features -> the first LAYERS layers of NVIDIA's stt_en_conformer_ctc_small (CC BY 4.0) -> a small head trained for this
   app (train_head.py) -> one score per 40 ms for every brawler, map and draft word. Plain C, one thread, no imports, so nothing depends on the browser. */
#define D 176
#define FF 704
#define NH 4
#define DK 44
#define MEL 80
#define KW 31
#define TMAX 420                 /* feature frames: 4.2 s */
#define NT (TMAX/4+2)
#define HC 256
#define VMAX 200
typedef float f32; typedef unsigned char u8; typedef signed char i8;
#define EXP __attribute__((visibility("default")))
static f32 fexp(f32 x){ if(x<-87)return 0; if(x>88)x=88; f32 z=x*1.44269504f; int n=(int)(z+(z<0?-.5f:.5f)); f32 r=x-n*.693147181f;
  f32 y=1+r*(1+r*(.5f+r*(.1666666f+r*(.0416666f+r*(.0083333f+r*.00138888f))))); union{int i;f32 f;}u; u.i=(n+127)<<23; return y*u.f; }
static f32 flog(f32 x){ union{f32 f;unsigned i;}u={x}; int e=(int)(u.i>>23)-127; u.i=(u.i&0x7fffff)|0x3f800000; f32 m=u.f; if(m>1.41421356f){m*=.5f;e++;} f32 t=(m-1)/(m+1),t2=t*t;
  return 2*t*(1+t2*(.33333333f+t2*(.2f+t2*(.14285714f+t2*.11111111f))))+e*.693147181f; }
static double dsin(double x){ const double P=6.283185307179586; x-=P*(double)(long)(x/P); if(x>P/2)x-=P; if(x<-P/2)x+=P; if(x>P/4)x=P/2-x; if(x<-P/4)x=-P/2-x; double s=x*x;
  return x*(1+s*(-1/6.+s*(1/120.+s*(-1/5040.+s*(1/362880.+s*(-1/39916800.+s/6227020800.)))))); }
#define dcos(x) dsin((x)+1.5707963267948966)
#define fsqrt __builtin_sqrtf

/* weights: laid out by export.py in this order, int8 with one scale per row, or float */
static u8 blob[14u<<20]; static f32 W[12u<<20]; static int nv,layers,ready; static f32 *wp;
EXP u8*ear_blob(void){return blob;}
typedef struct{f32*w,*b;}LN; typedef struct{f32*w,*b;}LIN;
typedef struct{LIN f1a,f1b,q,k,v,o,f2a,f2b,p1,p2;f32*pos,*u,*vv;LN n1,na,nc,n2,no;f32*dw,*db;}LAY;
static f32*c0w,*c0b,*c2w,*c2b; static LIN pre,hin,hout; static LAY L[16]; static f32*hw[3],*hb[3]; static LN hn;
static f32 mel[MEL][257],win[400]; static int ml[MEL],mh[MEL]; static f32 tw[512];
static u8*bp; static int ri(void){int v;__builtin_memcpy(&v,bp,4);bp+=4;return v;}
static f32*rd(void){ int kind=ri(),r=ri(),c=ri(); f32*o=wp; wp+=r*c; if(kind==0){__builtin_memcpy(o,bp,4*r*c);bp+=4*r*c;}
  else{ f32*s=(f32*)bp; i8*q=(i8*)(bp+4*r); for(int i=0;i<r;i++)for(int j=0;j<c;j++)o[i*c+j]=q[i*c+j]*s[i]; int n=4*r+r*c; bp+=(n+3)&~3; } return o; }
static LIN rl(void){LIN l;l.w=rd();l.b=rd();return l;} static LN rn(void){LN l;l.w=rd();l.b=rd();return l;}
EXP int ear_init(void){ bp=blob; wp=W; if(ri()!=0x31524145)return -1; nv=ri(); layers=ri();
  f32*fb=rd(); for(int i=0;i<MEL;i++){ml[i]=257;mh[i]=0;for(int j=0;j<257;j++){mel[i][j]=fb[i*257+j];if(mel[i][j]!=0){if(j<ml[i])ml[i]=j;mh[i]=j+1;}}} f32*wn=rd(); for(int i=0;i<400;i++)win[i]=wn[i];
  for(int i=0;i<256;i++){tw[2*i]=(f32)dcos(-6.283185307179586*i/512);tw[2*i+1]=(f32)dsin(-6.283185307179586*i/512);}
  c0w=rd();c0b=rd();c2w=rd();c2b=rd();pre=rl();
  for(int i=0;i<layers;i++){LAY*l=&L[i];l->n1=rn();l->f1a=rl();l->f1b=rl();l->na=rn();l->q=rl();l->k=rl();l->v=rl();l->pos=rd();l->u=rd();l->vv=rd();l->o=rl();l->nc=rn();l->p1=rl();l->dw=rd();l->db=rd();l->p2=rl();l->n2=rn();l->f2a=rl();l->f2b=rl();l->no=rn();}
  hn=rn();hin=rl();for(int i=0;i<3;i++){hw[i]=rd();hb[i]=rd();}hout=rl(); ready=1; return nv; }

/* y[n][o] = x[n][i] * w[o][i] + b */
static void lin(const f32*x,f32*y,int n,int in,int out,const LIN*l){ for(int t=0;t<n;t++){const f32*a=x+t*in;f32*o=y+t*out; int j=0;
  for(;j+4<=out;j+=4){const f32*w0=l->w+j*in,*w1=w0+in,*w2=w1+in,*w3=w2+in; f32 s0=0,s1=0,s2=0,s3=0;
    for(int i=0;i<in;i++){f32 v=a[i];s0+=v*w0[i];s1+=v*w1[i];s2+=v*w2[i];s3+=v*w3[i];} o[j]=s0+l->b[j];o[j+1]=s1+l->b[j+1];o[j+2]=s2+l->b[j+2];o[j+3]=s3+l->b[j+3];}
  for(;j<out;j++){const f32*w=l->w+j*in;f32 s=0;for(int i=0;i<in;i++)s+=a[i]*w[i];o[j]=s+l->b[j];} } }
static void norm(const f32*x,f32*y,int n,const LN*l){ for(int t=0;t<n;t++){const f32*a=x+t*D;f32*o=y+t*D;f32 m=0,v=0;for(int i=0;i<D;i++)m+=a[i];m/=D;for(int i=0;i<D;i++)v+=(a[i]-m)*(a[i]-m);v=1/fsqrt(v/D+1e-5f);for(int i=0;i<D;i++)o[i]=(a[i]-m)*v*l->w[i]+l->b[i];} }
static f32 sig(f32 x){return 1/(1+fexp(-x));}
static f32 F[TMAX+8][MEL],A[NT][D],B[NT][D],C[NT][FF],E[NT][D*2],P[2*NT][D],PP[2*NT][D],Q[NT][D],K[NT][D],V[NT][D],S1[176*(TMAX/2+2)*41],S2[NT][176*20],H0[NT][HC],H1[NT][HC],OUT[NT][VMAX];
static f32 pcm[TMAX*160+1024]; EXP f32*ear_pcm(void){return pcm;} EXP f32*ear_out(void){return &OUT[0][0];}

static void fft(f32*a){ /* 512 complex */ for(int i=1,j=0;i<512;i++){int b=256;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){f32 r=a[2*i],m=a[2*i+1];a[2*i]=a[2*j];a[2*i+1]=a[2*j+1];a[2*j]=r;a[2*j+1]=m;}}
  for(int n=2;n<=512;n<<=1){int h=n/2,s=512/n;for(int i=0;i<512;i+=n)for(int k=0;k<h;k++){f32 c=tw[2*k*s],d=tw[2*k*s+1],*u=a+2*(i+k),*v=a+2*(i+k+h);f32 r=v[0]*c-v[1]*d,m=v[0]*d+v[1]*c;v[0]=u[0]-r;v[1]=u[1]-m;u[0]+=r;u[1]+=m;}} }
static f32 xp[TMAX*160+1600];
static int feats(int n){ f32*x=xp+256; x[0]=pcm[0];for(int i=1;i<n;i++)x[i]=pcm[i]-.97f*pcm[i-1]; for(int i=1;i<=256;i++){x[-i]=x[i];x[n-1+i]=x[n-1-i];} int T=1+n/160; if(T>TMAX)T=TMAX;
  static f32 b[1024]; for(int t=0;t<T;t++){f32*s=xp+t*160+56;for(int i=0;i<1024;i++)b[i]=0;for(int i=0;i<400;i++)b[2*(i+56)]=s[i]*win[i];fft(b);f32 p[257];for(int i=0;i<257;i++)p[i]=b[2*i]*b[2*i]+b[2*i+1]*b[2*i+1];
    for(int m=0;m<MEL;m++){f32 v=0;for(int j=ml[m];j<mh[m];j++)v+=p[j]*mel[m][j];F[t][m]=flog(v+5.9604645e-8f);}}
  for(int m=0;m<MEL;m++){f32 a=0,v=0;for(int t=0;t<T;t++)a+=F[t][m];a/=T;for(int t=0;t<T;t++)v+=(F[t][m]-a)*(F[t][m]-a);v=1/(fsqrt(v/(T-1))+1e-5f);for(int t=0;t<T;t++)F[t][m]=(F[t][m]-a)*v;} return T; }

static int sub(int T){ int T1=(T-1)/2+1,T2=(T1-1)/2+1; /* conv 3x3 stride 2 pad 1, twice */
  for(int t=0;t<T1;t++)for(int f=0;f<40;f++){f32 a[9];for(int i=0;i<3;i++)for(int j=0;j<3;j++){int y=2*t+i-1,x=2*f+j-1;a[i*3+j]=(y<0||y>=T||x<0||x>=MEL)?0:F[y][x];}
    f32*o=S1+(t*40+f)*176;for(int c=0;c<176;c++){const f32*w=c0w+c*9;f32 s=c0b[c];for(int i=0;i<9;i++)s+=a[i]*w[i];o[c]=s>0?s:0;}}
  static f32 a[9*176];
  for(int t=0;t<T2;t++)for(int f=0;f<20;f++){for(int i=0;i<3;i++)for(int j=0;j<3;j++){int y=2*t+i-1,x=2*f+j-1;f32*d=a+(i*3+j)*176;if(y<0||y>=T1||x<0||x>=40)for(int c=0;c<176;c++)d[c]=0;else __builtin_memcpy(d,S1+(y*40+x)*176,704);}
    for(int c=0;c<176;c++){const f32*w=c2w+c*9*176;f32 s=0;for(int i=0;i<9*176;i++)s+=a[i]*w[i];s+=c2b[c];S2[t][c*20+f]=s>0?s:0;}}
  lin(&S2[0][0],&A[0][0],T2,3520,D,&pre); f32 q=fsqrt((f32)D); for(int t=0;t<T2;t++)for(int i=0;i<D;i++)A[t][i]*=q; return T2; }

static void ffn(int n,const LN*nn,const LIN*a,const LIN*b){ norm(&A[0][0],&B[0][0],n,nn);lin(&B[0][0],&C[0][0],n,D,FF,a);for(int t=0;t<n;t++)for(int i=0;i<FF;i++)C[t][i]*=sig(C[t][i]);lin(&C[0][0],&B[0][0],n,FF,D,b);for(int t=0;t<n;t++)for(int i=0;i<D;i++)A[t][i]+=.5f*B[t][i]; }
static void att(int n,LAY*l){ norm(&A[0][0],&B[0][0],n,&l->na);lin(&B[0][0],&Q[0][0],n,D,D,&l->q);lin(&B[0][0],&K[0][0],n,D,D,&l->k);lin(&B[0][0],&V[0][0],n,D,D,&l->v);
  static f32 z[D];LIN pl={l->pos,z};lin(&P[0][0],&PP[0][0],2*n-1,D,D,&pl); f32 sc=1/fsqrt((f32)DK);
  for(int t=0;t<n;t++){f32*o=B[t];for(int h=0;h<NH;h++){f32 a[NT],mx=-1e9f;const f32*q=Q[t]+h*DK,*u=l->u+h*DK,*v=l->vv+h*DK;f32 qu[DK],qv[DK];for(int i=0;i<DK;i++){qu[i]=q[i]+u[i];qv[i]=q[i]+v[i];}
      for(int j=0;j<n;j++){const f32*k=K[j]+h*DK,*p=PP[n-1-t+j]+h*DK;f32 s=0;for(int i=0;i<DK;i++)s+=qu[i]*k[i]+qv[i]*p[i];a[j]=s*sc;if(a[j]>mx)mx=a[j];}
      f32 z2=0;for(int j=0;j<n;j++){a[j]=fexp(a[j]-mx);z2+=a[j];} f32 r[DK]={0};for(int j=0;j<n;j++){f32 w=a[j]/z2;const f32*x=V[j]+h*DK;for(int i=0;i<DK;i++)r[i]+=w*x[i];}for(int i=0;i<DK;i++)o[h*DK+i]=r[i];}}
  lin(&B[0][0],&Q[0][0],n,D,D,&l->o);for(int t=0;t<n;t++)for(int i=0;i<D;i++)A[t][i]+=Q[t][i]; }
static void cnv(int n,LAY*l){ norm(&A[0][0],&B[0][0],n,&l->nc);lin(&B[0][0],&E[0][0],n,D,2*D,&l->p1);for(int t=0;t<n;t++)for(int i=0;i<D;i++)B[t][i]=E[t][i]*sig(E[t][i+D]);
  for(int t=0;t<n;t++){f32*o=Q[t];for(int i=0;i<D;i++)o[i]=l->db[i];for(int k=0;k<KW;k++){int y=t+k-15;if(y<0||y>=n)continue;const f32*w=l->dw+k*D,*x=B[y];for(int i=0;i<D;i++)o[i]+=w[i]*x[i];}for(int i=0;i<D;i++)o[i]*=sig(o[i]);}
  lin(&Q[0][0],&B[0][0],n,D,D,&l->p2);for(int t=0;t<n;t++)for(int i=0;i<D;i++)A[t][i]+=B[t][i]; }
/* head: norm, linear, three dilated convolutions with skips, linear, log softmax */
static void head(int n){ norm(&A[0][0],&B[0][0],n,&hn);lin(&B[0][0],&H0[0][0],n,D,HC,&hin);for(int t=0;t<n;t++)for(int i=0;i<HC;i++)if(H0[t][i]<0)H0[t][i]=0;
  static f32 a[5*HC];for(int c=0,d=1;c<3;c++,d*=2){for(int t=0;t<n;t++){for(int k=0;k<5;k++){int y=t+(k-2)*d;if(y<0||y>=n)for(int i=0;i<HC;i++)a[k*HC+i]=0;else __builtin_memcpy(a+k*HC,H0[y],4*HC);}LIN q={hw[c],hb[c]};lin(a,H1[t],1,5*HC,HC,&q);}
    for(int t=0;t<n;t++)for(int i=0;i<HC;i++)H0[t][i]+=H1[t][i]>0?H1[t][i]:0;}
  for(int t=0;t<n;t++){lin(H0[t],OUT[t],1,HC,nv,&hout);f32 mx=-1e9f,z=0;for(int i=0;i<nv;i++)if(OUT[t][i]>mx)mx=OUT[t][i];for(int i=0;i<nv;i++)z+=fexp(OUT[t][i]-mx);z=mx+flog(z);for(int i=0;i<nv;i++)OUT[t][i]-=z;} }
static int encode(int n){ if(!ready||n<1600)return 0; if(n>TMAX*160-160)n=TMAX*160-160; int T=sub(feats(n));
  for(int i=0;i<2*T-1;i++){int p=T-1-i;for(int j=0;j<D/2;j++){double w=1;/* 10000^(-2j/D) */ static double iv[D/2];if(iv[1]==0){double b=.90062802021;/* 10000^(-2/176) */double r=1;for(int q=0;q<D/2;q++){iv[q]=r;r*=b;}}w=iv[j];P[i][2*j]=(f32)dsin(p*w);P[i][2*j+1]=(f32)dcos(p*w);}}
  for(int i=0;i<layers;i++){LAY*l=&L[i];ffn(T,&l->n1,&l->f1a,&l->f1b);att(T,l);cnv(T,l);ffn(T,&l->n2,&l->f2a,&l->f2b);norm(&A[0][0],&B[0][0],T,&l->no);__builtin_memcpy(A,B,sizeof(f32)*T*D);} return T; }
EXP f32*ear_enc(void){return &A[0][0];}
EXP int ear_encode(int n){return encode(n);}
/* returns the number of 40 ms steps; ear_out() holds steps x VMAX log-probabilities */
EXP int ear_run(int n){int T=encode(n);if(T)head(T);return T;}
