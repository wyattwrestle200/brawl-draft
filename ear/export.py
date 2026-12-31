#!/usr/bin/env python3
"""export.py model.onnx head.npz out.bin - pack NVIDIA's stt_en_conformer_ctc_small (first LAYERS layers) and our head for ear.c"""
import struct,sys
import numpy as np, onnx
from onnx import numpy_helper as H
LAYERS=12
def melfb(sr=16000,nfft=512,nm=80):
    f=lambda m:np.where(m<15,m*200/3,1000*np.exp(np.log(6.4)/27*(m-15)));h=lambda z:np.where(z<1000,z*3/200,15+np.log(np.maximum(z,1)/1000)*27/np.log(6.4))
    p=f(np.linspace(0,h(np.array(8000.)),nm+2));b=np.arange(nfft//2+1)*sr/nfft;W=np.zeros((nm,len(b)))
    for i in range(nm):
        l,c,r=p[i:i+3];W[i]=np.maximum(0,np.minimum((b-l)/(c-l),(r-b)/(r-c)))*2/(r-l)
    return W
def main(src,head,out):
    m=onnx.load(src);I={t.name:H.to_array(t) for t in m.graph.initializer};N={n.name:n for n in m.graph.node}
    mm=lambda k:next(I[i] for i in N['/'+k+'/MatMul'].input if i in I).T            # to [out][in]
    o=bytearray();S={}
    def put(a,q=False):
        a=np.asarray(a,np.float32);a=a.reshape(a.shape[0],-1) if a.ndim>1 else a.reshape(1,-1);r,c=a.shape
        o.extend(struct.pack('<3i',int(q),r,c))
        if not q:o.extend(a.astype('<f4').tobytes());return
        s=np.abs(a).max(1)/127+1e-12;b=s.astype('<f4').tobytes()+np.clip(np.round(a/s[:,None]),-127,127).astype(np.int8).tobytes();o.extend(b+b'\0'*(-len(b)%4))
    hd=np.load(head);nv=hd['out_w'].shape[0];o.extend(struct.pack('<3i',0x31524145,nv,LAYERS))
    put(melfb());put(np.hanning(400))
    p='encoder.pre_encode.';put(I[p+'conv.0.weight'].reshape(176,9));put(I[p+'conv.0.bias']);w=I[p+'conv.2.weight'];put(w.transpose(0,2,3,1).reshape(176,-1),1);put(I[p+'conv.2.bias']);put(mm('pre_encode/out'),1);put(I[p+'out.bias'])
    for i in range(LAYERS):
        e=f'encoder.layers.{i}.';g=f'layers.{i}/'
        def ln(k):put(I[e+k+'.mod.weight']);put(I[e+k+'.mod.bias'])
        def li(k):put(mm(g+k.replace('.','/')),1);put(I[e+k+'.bias'])
        ln('norm_feed_forward1');li('feed_forward1.linear1');li('feed_forward1.linear2');ln('norm_self_att')
        for k in 'qkv':li('self_attn.linear_'+k)
        put(mm(g+'self_attn/linear_pos'),1);put(I[e+'self_attn.pos_bias_u'].reshape(-1));put(I[e+'self_attn.pos_bias_v'].reshape(-1));li('self_attn.linear_out');ln('norm_conv')
        c=e+'conv.';put(I[c+'pointwise_conv1.weight'][:,:,0],1);put(I[c+'pointwise_conv1.bias'])
        b=c+'batch_norm.mod.';sc=I[b+'weight']/np.sqrt(I[b+'running_var']+1e-5)          # batch norm folded into the depthwise convolution
        put((I[c+'depthwise_conv.weight'][:,0,:]*sc[:,None]).T);put((I[c+'depthwise_conv.bias']-I[b+'running_mean'])*sc+I[b+'bias'])
        put(I[c+'pointwise_conv2.weight'][:,:,0],1);put(I[c+'pointwise_conv2.bias']);ln('norm_feed_forward2');li('feed_forward2.linear1');li('feed_forward2.linear2');ln('norm_out')
    put(hd['n_w']);put(hd['n_b']);put(hd['in_w'],1);put(hd['in_b'])
    for i in range(3):put(hd[f'c{i}_w'].transpose(0,2,1).reshape(256,-1),1);put(hd[f'c{i}_b'])   # [out][5][256]
    put(hd['out_w'],1);put(hd['out_b']);open(out,'wb').write(o);print(len(o)/1e6,'MB',nv,'words')
if __name__=='__main__':main(*sys.argv[1:4])
