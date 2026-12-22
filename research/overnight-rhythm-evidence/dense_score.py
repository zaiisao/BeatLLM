"""Score fixed-skeleton dense controls against saved, identical skeletons."""
from dense_candidates import *
def main():
    sk=skeletons()
    man={r['id']:r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30}
    gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    loc=collections.defaultdict(list)
    for r in read(OLD/'segments_local.jsonl'):loc[r['id']]+=r['events']
    for v in loc.values():v.sort()
    et={r['id']:r['events'] for r in read(OUT/'dense_et.jsonl')}
    cnn={r['id']:r['events'] for r in read(OUT/'dense_c001.jsonl')}
    local_dense={r['id']:r['events'] for r in read(OUT/'local_dense_v2.jsonl')}
    assert set(et)==set(cnn)==set(local_dense)==set(sk)==set(man)
    rows=[]
    for rid,sks in sk.items():
      g=gold[rid];corp=man[rid]['rows']['joint_list']['corpus']
      for name,s in sks.items():
        base=score(s,g);local=retime(s,loc[rid])[0]
        methods={'identity':s,'local_o2':local,**et[rid][name],'c001_dense':cnn[rid][name],**local_dense[rid][name]}
        broad=match([t for t,k in g],[t for t,k in s],.15)
        for method,ev in methods.items():
          assert len(ev)==len(s) and [k for t,k in ev]==[k for t,k in s]
          ds=[v[0]-u[0] for u,v in zip(s,ev)]
          near=lambda t:any(abs(t-z)<=.10+EPS for z in [4.5,8.5,12.5,16.5,20.5,24.5,27.5])
          residual=[(ev[j][0]-g[i][0])*1000 for i,j in broad]
          rows.append(dict(id=rid,corpus=corp,skeleton=name,method=method,
              continuous=score(ev,g,s),frame=score(ev,g,s,True),
              displacement_ms=[round(x*1000,5) for x in ds],
              seam_moved=sum(abs(x)>EPS and near(s[i][0]) for i,x in enumerate(ds)),
              seam_total=sum(near(t) for t,k in s),
              broad_residual_ms=residual,broad_downbeat_residual_ms=[(ev[j][0]-g[i][0])*1000 for i,j in broad if g[i][1]]))
    lines(OUT/'dense_scored.jsonl',rows)
    idx={(r['id'],r['skeleton'],r['method']):r for r in rows}
    groups=collections.defaultdict(list)
    for r in rows:groups[r['skeleton'],r['method']].append(r)
    out={}
    for (s,m),rs in groups.items():
      z=dict(n=len(rs),macro={},paired={},corpus={},leave_one_corpus_out={})
      for k in rs[0]['continuous']:
        z['macro'][k]=dict(continuous=statistics.mean(r['continuous'][k]['f'] for r in rs),
          frame=statistics.mean(r['frame'][k]['f'] for r in rs),
          rescued=sum(r['continuous'][k]['rescued'] for r in rs),spoiled=sum(r['continuous'][k]['spoiled'] for r in rs))
        z['paired'][k]={}
        for other in ('identity','local_o2','grid_dense','subgrid_offsupport','subgrid_supported','c001_dense','local_grid','local_subgrid_offsupport','local_subgrid_supported','local_c001'):
          if (rs[0]['id'],s,other) not in idx or other==m:continue
          z['paired'][k][other]=paired([r['continuous'][k]['f']-idx[r['id'],s,other]['continuous'][k]['f'] for r in rs])
      ds=[x for r in rs for x in r['displacement_ms']]
      moved=[x for x in ds if abs(x)>1e-5]
      z['movement']=dict(total=len(ds),moved=len(moved),histogram=dict(collections.Counter(str(x) for x in ds)),
          seam_moved=sum(r['seam_moved'] for r in rs),seam_total=sum(r['seam_total'] for r in rs))
      for field in ('broad_residual_ms','broad_downbeat_residual_ms'):
        v=[x for r in rs for x in r[field]]
        z[field]=dict(n=len(v),bias=statistics.mean(v) if v else None,mae=statistics.mean(map(abs,v)) if v else None)
      for corp in sorted({r['corpus'] for r in rs}):
        for tag,subset in [('corpus',[r for r in rs if r['corpus']==corp]),('leave_one_corpus_out',[r for r in rs if r['corpus']!=corp])]:
          if subset:z[tag][corp]={k:paired([r['continuous'][k]['f']-idx[r['id'],s,'identity']['continuous'][k]['f'] for r in subset]) for k in ('beat20','downbeat20','beat50','downbeat50')}
      out[s+'|'+m]=z
    dump(OUT/'dense_summary.json',out)
if __name__=='__main__':main()
