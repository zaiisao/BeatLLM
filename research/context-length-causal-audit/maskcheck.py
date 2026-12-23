"""Layerwise masked-content and cache checks on fixed smoke recordings."""
from run import *
def states(b,x,m,p,indices):
 out={};hs=[]
 def hook(i):
  def f(mod,args,v):
   if isinstance(v,tuple):v=v[0]
   out[i]=v[0,indices].float().cpu()
  return f
 for i,layer in enumerate(b.model.model.language_model.layers):hs.append(layer.register_forward_hook(hook(i)))
 try:h,_=forward(b,x,m,p)
 finally:
  for hdl in hs:hdl.remove()
 return out
def dif(a,b):
 v=a-b
 return dict(mae=v.abs().mean(-1).tolist(),maximum=v.abs().amax(-1).tolist())
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 selected=sorted(SMOKE,key=lambda s:hashlib.sha256(('mask|'+s).encode()).hexdigest())[:3]
 out=[];text_positions=[]
 with torch.inference_mode():
  for rid in selected:
   for cond in ('A1','A2','A3','A4'):
    ax,am,ap,ae,_=ainput(l,rid,cond,30)
    af=ap.clone();af[0]=af[1]
    h1,_=forward(b,ax,am,ap);h2,_=forward(b,ax,am,af)
    text_positions.append(dict(id=rid,condition=cond,visible_position_ids_equal=bool(torch.equal(ap[0],af[0])),
      hidden_difference=dif(h1[0,-1:].float().cpu(),h2[0,-1:].float().cpu())))
    del h1,h2
   x,m,p,end,meta=binput(l,rid,0,'B0','joint_list')
   # Preserve batch size and all positions while perturbing only masked values.
   rand=x.clone();masked=m[0]==0
   gen=torch.Generator(device=x.device).manual_seed(20261223)
   rand[:,masked]=torch.randn(rand[:,masked].shape,device=x.device,dtype=x.dtype,generator=gen)
   xx,mm,pp,e,_=binput(l,rid,0,'B4','joint_list')
   xx=xx.expand(2,-1,-1).contiguous();mm=mm.expand(2,-1).contiguous();pp=positions(mm)
   assert e==end and x.shape==xx.shape
   x6,m6,p6,e6,_=binput(l,rid,0,'B6','joint_list')
   x6,m6,p6=make_batch(x6,bs=2)
   s0=states(b,x,m,p,[end,x.shape[1]-1])
   sr=states(b,rand,m,p,[end,x.shape[1]-1])
   repeat=states(b,x,m,p,[end,x.shape[1]-1])
   s4=states(b,xx,mm,pp,[end,xx.shape[1]-1])
   s6=states(b,x6,m6,p6,[e6,x6.shape[1]-1])
   # Cached and full prefill score the identical next token after the same input.
   h,cache=forward(b,x6,m6,p6,use_cache=True)
   tid=b.model.lm_head(h[0,-1]).argmax().reshape(1,1).expand(2,-1)
   emb=b.embedding_layer(tid);n=x6.shape[1]
   cm=torch.cat((m6,m6.new_ones((2,1))),1)
   cp=p6[:,:,-1:]+1
   hc,_=forward(b,emb,cm,cp,cache,True)
   hf,_=forward(b,torch.cat((x6,emb),1),cm,positions(cm))
   out.append(dict(id=rid,layout=meta,layer_differences={str(i):dict(masked_content=dif(s0[i],sr[i]),
     repeat=dif(s0[i],repeat[i]),masked_vs_visible=dif(s0[i],s4[i]),masked_vs_target=dif(s0[i],s6[i])) for i in s0},
     cache_vs_full=dif(hc[0,-1:].float().cpu(),hf[0,-1:].float().cpu()),
     cache_top=int(b.model.lm_head(hc[0,-1]).argmax()),full_top=int(b.model.lm_head(hf[0,-1]).argmax())))
 write(D/'mask_layers.json',out)
 write(D/'text_position_contract.json',text_positions)
if __name__=='__main__':main()
