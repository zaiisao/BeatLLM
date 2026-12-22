"""Compare actual native/dense controls on the same fixed skeletons."""
from timing import *
import numpy as np
def peakshift(s,peaks,d):
    ds=[]
    for t,k in s:
        options=[(float(v),float(i)/50) for i,v in peaks[k] if abs(i/50-t)<=.05+EPS]
        if not options:ds.append(0.);continue
        _,v=min(options,key=lambda z:(-z[0],abs(z[1]-t),z[1]))
        ds.append(v-t)
    return safe_shift(s,ds,d)
def main():
    native={r['id']:r for r in read(OUT/'native_controls.jsonl')}
    cnn={r['id']:r for r in read(OUT/'c001_peaks.jsonl')}
    gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    full={r['id']:r for r in read(OLD/'original_0.jsonl')}
    stand={(r['id'],r['task']):r for r in read(OLD/'standalone_0.jsonl')}
    for r in read(OLD/'historical_standalone.jsonl'):stand[r['id'],r['task']]=r['prediction']
    local=collections.defaultdict(list)
    for r in read(OLD/'segments_local.jsonl'):local[r['id']]+=r['events']
    out=[];details=[]
    for r in read(OLD/'manifest.jsonl'):
        if r['duration_s']!=30:continue
        ident=r['id'];assert ident in native
        d=30;g=gold[ident];s=native_events(r['native']);n=native[ident];z=n['full']
        new=native_events(z);localsorted=sorted(local[ident])
        lnat=sorted((t/50,'DB' if t in set(sum((p['downbeat_frames'] for p in n['local']),[])) else 'B')
                    for t in set(sum((p['beat_frames']+p['downbeat_frames'] for p in n['local']),[])))
        joint=parse(full[ident]['text'],d,'joint_list',full[ident]['eos'])[0]
        ss=[]
        for task in ('beat_list','downbeat_list'):
            p=stand[ident,task];ss.append([v for v,k in parse(p['text'],d,task,p['eos'])[0]])
        combo=combine(*ss)
        grid=z['grid_peaks'];ps=z['subbeat_peaks'];pd=z['subdb_peaks']
        supp=z['supported_subbeat_peaks'];sdp=z['supported_subdb_peaks']
        peaksets={'grid_dense_tatum_proxy':{'B':grid,'DB':grid},
                  'subgrid_premask_offsupport':{'B':ps,'DB':pd},
                  'subgrid_supported':{'B':supp,'DB':sdp}}
        for skname,sk in [('native',s),('joint',joint),('combined',combo)]:
            methods={'identity':sk,'local_o2':retime(sk,localsorted)[0]}
            for name,pk in peaksets.items():methods[name]=peakshift(sk,pk,d)
            cp=cnn[ident]['peaks'];methods['c001_beat_logits']=peakshift(sk,{'B':cp,'DB':cp},d)
            if skname=='native':methods.update(local_native=retime(sk,lnat)[0],native_replay=new)
            for name,ev in methods.items():
                moved=[(b[0]-a[0])*1000 for a,b in zip(sk,ev)]
                zc=score(ev,g,sk);zf=score(ev,g,sk,True)
                out.append(dict(id=ident,corpus=r['rows']['joint_list']['corpus'],skeleton=skname,method=name,
                    continuous=zc,frame=zf,moved=sum(abs(v)>1e-6 for v in moved),
                    n=len(sk),displacement_ms=moved))
            # Fixed pre-correction broad matches, independent of method.
        replay=match([t for t,k in s],[t for t,k in new],.000001)
        details.append(dict(id=ident,n_saved=len(s),n_reencoded=len(new),exact_matches=len(replay),
            native_candidate_frames=z['candidate_frames'],total_frames=z['n_frames']))
    lines(OUT/'extra_timing_recordings.jsonl',out);lines(OUT/'native_replay.jsonl',details)
    idx={(r['id'],r['skeleton'],r['method']):r for r in out};groups=collections.defaultdict(list)
    for r in out:groups[r['skeleton'],r['method']].append(r)
    summary={}
    for (sk,m),rs in sorted(groups.items()):
        base=[idx[r['id'],sk,'identity'] for r in rs];v={}
        for k in rs[0]['continuous']:
            vals=[r['continuous'][k]['f'] for r in rs];bv=[r['continuous'][k]['f'] for r in base]
            v[k]=dict(macro=statistics.mean(vals),vs_identity=paired([a-b for a,b in zip(vals,bv)]),
                frame_macro=statistics.mean(r['frame'][k]['f'] for r in rs),
                rescued=sum(r['continuous'][k]['rescued'] for r in rs),
                spoiled=sum(r['continuous'][k]['spoiled'] for r in rs))
        summary[sk+'|'+m]=dict(n=len(rs),metrics=v,moved=sum(r['moved'] for r in rs),events=sum(r['n'] for r in rs))
    for (sk,m),rs in sorted(groups.items()):
        if m!='local_o2':continue
        for (sk2,other),ors in sorted(groups.items()):
            if sk2!=sk or other in ('identity','local_o2','native_replay'):continue
            zi={}
            for k in rs[0]['continuous']:
                vals=[r['continuous'][k]['f']-idx[r['id'],sk,other]['continuous'][k]['f'] for r in rs]
                zi[k]=paired(vals)
            summary[sk+'|local_o2_minus_'+other]=dict(n=len(rs),paired=zi)
    dump(OUT/'extra_timing_summary.json',summary)
if __name__=='__main__':main()
