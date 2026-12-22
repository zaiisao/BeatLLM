"""Fixed-skeleton retiming. No labels are used to choose displacements."""
import sys,json,math,random,statistics,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from data import read,OUT as OLD
from score import parse,combine
from segments import windows
OUT=Path('experiments/overnight_rhythm_evidence')
EPS=1e-9
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def lines(path,rs):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        for r in rs:f.write(json.dumps(r,allow_nan=False)+'\n')
    tmp.replace(path)
def native_events(n):
    b=set(n['beat_frames']);d=set(n['downbeat_frames'])
    return [(v/50,'DB' if v in d else 'B') for v in sorted(b|d)]
def pairs(a,b,tol):
    return sorted((abs(x-y),i,j) for i,x in enumerate(a) for j,y in enumerate(b) if abs(x-y)<=tol+EPS)
def retime(s,local,radius=.05):
    a=[v for v,k in s];b=[v for v,k in local]
    useda=set();usedb=set();disp=[0.]*len(a)
    for _,i,j in pairs(a,b,radius):
        if i not in useda and j not in usedb:
            useda.add(i);usedb.add(j);disp[i]=b[j]-a[i]
    out=[(v+disp[i],k) for i,(v,k) in enumerate(s)]
    assert all(out[i][0]<out[i+1][0] for i in range(len(out)-1)), 'retiming changed order'
    return out,disp,len(useda)
def safe_shift(s,disp,d):
    # Reject invalid proposals by reverting involved events until ordered.
    delta=list(disp)
    for i,(t,_) in enumerate(s):
        if not 0<=t+delta[i]<d:delta[i]=0.
    while True:
        bad=[i for i in range(len(s)-1) if s[i][0]+delta[i]>=s[i+1][0]+delta[i+1]]
        if not bad:break
        for i in bad:delta[i]=delta[i+1]=0.
    return [(t+delta[i],k) for i,(t,k) in enumerate(s)]
def match(g,p,tol):
    """Ordered maximum cardinality, minimum total absolute error tie break."""
    n,m=len(g),len(p)
    dp=[[(0,0.)]*(m+1) for _ in range(n+1)]
    act=[bytearray(m+1) for _ in range(n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            best=dp[i-1][j];a=1
            if dp[i][j-1]>best:best=dp[i][j-1];a=2
            d=abs(g[i-1]-p[j-1])
            if d<=tol+EPS:
                z=(dp[i-1][j-1][0]+1,dp[i-1][j-1][1]-d)
                if z>=best:best=z;a=3
            dp[i][j]=best;act[i][j]=a
    out=[];i=n;j=m
    while i and j:
        a=act[i][j]
        if a==3:out.append((i-1,j-1));i-=1;j-=1
        elif a==1:i-=1
        else:j-=1
    return out[::-1]
def countmatch(g,p,tol):
    # Two-pointer interval matching maximizes cardinality for sorted points.
    i=j=n=0
    while i<len(g) and j<len(p):
        if p[j]<g[i]-tol-EPS:j+=1
        elif g[i]<p[j]-tol-EPS:i+=1
        else:n+=1;i+=1;j+=1
    return n
def f1(g,p,t):
    n=countmatch(g,p,t)
    return 2*n/(len(g)+len(p)) if g or p else 1.
def score(s,g,base=None,frame=False):
    out={}
    for kind in ('beat','downbeat'):
        p=[t for t,k in s if kind=='beat' or k=='DB']
        ref=[t for t,k in g if kind=='beat' or k]
        if frame:p=[round(t*50)/50 for t in p];ref=[round(t*50)/50 for t in ref]
        for ms in (20,50,70):
            tol=ms/1000;ps=match(ref,p,tol);n=len(ps)
            err=[(p[j]-ref[i])*1000 for i,j in ps];abs_err=[abs(x) for x in err]
            z=dict(f=2*n/(len(ref)+len(p)) if ref or p else 1.,
                precision=n/len(p) if p else float(not ref),recall=n/len(ref) if ref else float(not p),
                count_error=len(p)-len(ref),matches=n,bias_ms=statistics.mean(err) if err else None,
                mae_ms=statistics.mean(abs_err) if err else None,median_ae_ms=statistics.median(abs_err) if err else None)
            if base is not None:
                bp=[t for t,k in base if kind=='beat' or k=='DB']
                if frame:bp=[round(t*50)/50 for t in bp]
                old={i for i,j in match(ref,bp,tol)};new={i for i,j in ps}
                z.update(rescued=len(new-old),spoiled=len(old-new))
            out[kind+str(ms)]=z
    return out
def boot(vals):
    import numpy as np
    x=np.asarray(vals,float);rng=np.random.default_rng(20261223)
    v=x[rng.integers(0,len(x),size=(20000,len(x)))].mean(1)
    return [float(y) for y in np.quantile(v,[.025,.975])]
def paired(vals):
    return dict(n=len(vals),difference=statistics.mean(vals),ci95=boot(vals),
        wins=sum(x>1e-12 for x in vals),losses=sum(x< -1e-12 for x in vals),ties=sum(abs(x)<=1e-12 for x in vals))
def main():
    man=read(OLD/'manifest.jsonl');gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    local=collections.defaultdict(list)
    for r in read(OLD/'segments_local.jsonl'):
        lo,hi=r['owned']
        assert all(lo<=t<hi for t,k in r['events'])
        local[r['id']]+=r['events']
    for k in local:local[k].sort()
    full={r['id']:r for r in read(OLD/'original_0.jsonl')}
    stand={(r['id'],r['task']):r for r in read(OLD/'standalone_0.jsonl')}
    for r in read(OLD/'historical_standalone.jsonl'):
        z=r['prediction'];stand[r['id'],r['task']]={'text':z.get('prediction',z.get('generated_text',z.get('response',''))),'historical':z}
    results=[];perm_agg=collections.defaultdict(lambda:[0.,0.,0.,0.,0.,0.])
    for e in man:
        d=e['duration_s'];rid=e['id']
        if d==5:continue
        s=native_events(e['native']);g=gold[rid];loc=local[rid]
        joint=parse(full[rid]['text'],d,'joint_list',full[rid]['eos'])[0]
        sb=[]
        for task in ('beat_list','downbeat_list'):
            p=stand[rid,task]
            if 'historical' in p:
                z=p['historical'];text=z.get('text',z.get('response',z.get('generated_text',z.get('prediction',''))))
                # Historical files use the generated response field.
                if not isinstance(text,str):raise ValueError('unexpected historical response')
                eos=z.get('eos',not z.get('truncated',False))
            else:text=p['text'];eos=p['eos']
            sb.append([v for v,k in parse(text,d,task,eos)[0]])
        combined=combine(*sb)
        corrected,disp,nmatch=retime(s,loc)
        sources={'identity':s,'local_o2':corrected,'full_o2':retime(s,joint)[0]}
        for ms in (-40,-20,20,40):sources[f'shift_{ms:+d}']=safe_shift(s,[ms/1000]*len(s),d)
        for name,skel in [('own_joint',joint),('own_combined',combined)]:
            fixed,delta,n=retime(skel,loc)
            for label,events in [(name,skel),(name+'_local',fixed)]:
                results.append(dict(id=rid,duration_s=d,corpus=e['rows']['joint_list']['corpus'],method=label,
                    continuous=score(events,g,skel),frame=score(events,g,skel,True),matched=n if label.endswith('_local') else 0,
                    moved=sum(abs(x)>1e-8 for x in delta) if label.endswith('_local') else 0))
        for name,events in sources.items():
            results.append(dict(id=rid,duration_s=d,corpus=e['rows']['joint_list']['corpus'],method=name,
                continuous=score(events,g,s),frame=score(events,g,s,True),
                matched=nmatch if name=='local_o2' else None,moved=sum(abs(x[0]-y[0])>1e-8 for x,y in zip(s,events))))
        rng=random.Random(f'20261223|{rid}')
        gb=[t for t,k in g];gd=[t for t,k in g if k];vals=[]
        for j in range(1000):
            ds=disp.copy();rng.shuffle(ds);ev=safe_shift(s,ds,d)
            pb=[t for t,k in ev];pd=[t for t,k in ev if k=='DB']
            v=[f1(ref,p,ms/1000) for ref,p in [(gb,pb),(gd,pd)] for ms in (20,50,70)]
            vals.append(v)
            agg=perm_agg[d,j]
            for h,x in enumerate(v):agg[h]+=x
        results.append(dict(id=rid,duration_s=d,corpus=e['rows']['joint_list']['corpus'],method='permutation_mean',
            permutation_f={f'{kind}{ms}':statistics.mean(v[ki*3+mi] for v in vals)
                for ki,kind in enumerate(('beat','downbeat')) for mi,ms in enumerate((20,50,70))}))
    lines(OUT/'timing_recordings.jsonl',results)
    dump(OUT/'permutation_distribution.json',[dict(duration_s=d,draw=j,macro=[v/59 for v in vals])
         for (d,j),vals in sorted(perm_agg.items())])
    summarize(results)
def summarize(rs):
    idx={(r['id'],r['method']):r for r in rs};groups=collections.defaultdict(list)
    for r in rs:groups[r['duration_s'],r['method']].append(r)
    out={}
    for (d,m),g in sorted(groups.items()):
        if m=='permutation_mean':
            vals={k:[r['permutation_f'][k] for r in g] for k in g[0]['permutation_f']}
        else:vals={k:[r['continuous'][k]['f'] for r in g] for k in g[0]['continuous']}
        z={'macro':{k:statistics.mean(v) for k,v in vals.items()},'paired_vs_identity':{}}
        base='own_joint' if m.startswith('own_joint') else 'own_combined' if m.startswith('own_combined') else 'identity'
        if m!=base:
            for k,v in vals.items():
                b=[idx[r['id'],base]['continuous'][k]['f'] for r in g]
                z['paired_vs_identity'][k]=paired([a-bb for a,bb in zip(v,b)])
        if m!='permutation_mean':
            z['frame_macro']={k:statistics.mean(r['frame'][k]['f'] for r in g) for k in g[0]['frame']}
            z['rescued_spoiled']={k:[sum(r['continuous'][k][v] for r in g) for v in ('rescued','spoiled')] for k in g[0]['continuous']}
            z['moved']=sum(r.get('moved') or 0 for r in g)
            z['matched']=sum(r.get('matched') or 0 for r in g)
        out[f'{d}|{m}']=z
    dump(OUT/'timing_summary.json',out)
if __name__=='__main__':main()
