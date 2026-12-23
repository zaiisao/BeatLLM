from core import *
from common import setup,restore
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
 r=json.loads(PRO.read_text())['panel'][0];z=loadproj(r);l=Layout(b,cfg)
 with torch.inference_mode():
  p=z['local'][0];m,k=l.block(p,0)
  q,ids=l.question(question(0,5));x=torch.cat((m,q),1)
  standard=interleave_explicit_anchors(*[v.to('cuda:0') for v in p],b.tokenizer,b.embedding_layer,cfg)
  assert torch.equal(m,standard.to(m.dtype))
  n=x.shape[1];base=make_batch(x)
  h,_=forward(b,*base)
  h2,_=forward(b,*make_batch(x,bs=2))
  shifted=positions(base[1],torch.arange(n,device=x.device)[None]+1000)
  hs,_=forward(b,x,base[1],shifted)
  pad=2500
  zero=x.new_zeros((1,pad,x.shape[-1]))
  mask=torch.cat((torch.zeros((1,pad),device=x.device,dtype=torch.long),base[1]),1)
  rope=torch.cat((torch.zeros((1,pad),device=x.device,dtype=torch.long),torch.arange(n,device=x.device)[None]),1)
  padded=make_batch(torch.cat((zero,x),1),rope=rope,mask=mask,bs=2)
  hp,_=forward(b,*padded)
  # Change masked values to detect leakage independently from recurrent boundary effects.
  xx=padded[0].clone();xx[:,:pad]=torch.randn_like(xx[:,:pad])
  hr,_=forward(b,xx,padded[1],padded[2])
  single=make_batch(torch.cat((zero,x),1),rope=rope,mask=mask,bs=1)
  hsingle,_=forward(b,*single)
  hb,cache=forward(b,*base,use_cache=True)
  next_id=b.model.lm_head(hb[0,-1]).argmax().reshape(1,1)
  e=b.embedding_layer(next_id);mask2=torch.ones((1,n+1),device=x.device,dtype=torch.long)
  pc=positions(torch.ones((1,1),device=x.device,dtype=torch.long),torch.tensor([[n]],device=x.device))
  pc[0]=n
  hc,_=forward(b,e,mask2,pc,cache,True)
  hf,_=forward(b,torch.cat((x,e),1),mask2,positions(mask2))
  def diff(v,w):
   d=(v.float()-w.float()).abs();return dict(max=float(d.max()),mae=float(d.mean()))
  cfgq=b.model.config.text_config
  import inspect,transformers
  import transformers.models.qwen3_5.modeling_qwen3_5 as qm
  out=dict(id=r['id'],music=tensor_info(m),timestamps=tensor_info(standard),question_ids=ids.tolist(),
    layout=dict(music_tokens=m.shape[1],question_tokens=q.shape[1],pad=pad),
    layer_types=cfgq.layer_types,rope=cfgq.rope_parameters,conv_kernel=cfgq.linear_conv_kernel_dim,
    source_sha256=sha(qm.__file__),transformers=transformers.__version__,
    diffs=dict(batch1_vs2=diff(h[0,-1],h2[0,-1]),uniform_offset=diff(h[0,-1],hs[0,-1]),
      masked_vs_base_batch2=diff(h2[0,-1],hp[0,-1]),masked_content_change=diff(hp[0,-1],hr[0,-1]),
      masked_batch1_vs_base=diff(h[0,-1],hsingle[0,-1]),cached_vs_prefill=diff(hc[0,-1],hf[0,-1])),
    first_ids=[int(next_id.item()),int(b.model.lm_head(hc[0,-1]).argmax()),int(b.model.lm_head(hf[0,-1]).argmax())])
 write(D/'contracts.json',out)
 print(json.dumps(out['diffs'],indent=2),flush=True)
if __name__=='__main__':main()
