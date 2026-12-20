"""Event-position error decomposition for joint generations, without correcting outputs."""
import collections,json,re,statistics
from common import OUT
from bundles import read
from summarize import ci
def align(g,p,tol):
    n,m=len(g),len(p);dp=[[(0,0,0) for j in range(m+1)] for i in range(n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            a=[(*dp[i-1][j][:2],1),(*dp[i][j-1][:2],2)]
            d=abs(g[i-1][0]-p[j-1][0])
            if d<=tol+1e-9:
                x,y,_=dp[i-1][j];a.append((x+1,y-d,3))
            dp[i][j]=max(a,key=lambda z:(z[0],z[1],z[2]==3))
    pairs=[];i=n;j=m
    while i and j:
        op=dp[i][j][2]
        if op==3:pairs.append((i-1,j-1));i-=1;j-=1
        elif op==1:i-=1
        else:j-=1
    return list(reversed(pairs))
def score(r,p):
    dur=float(r['duration_s']);db=set(r['target_downbeat_frames'])
    g=[(f/50,'DB' if f in db else 'B') for f in r['target_frames']]
    pred=[]
    for line in p['text'].splitlines():
        z=re.fullmatch(r'\s*(\d+\.\d{2}):\s*(B|DB)\s*',line)
        if z and 0<=float(z[1])<dur:pred.append((float(z[1]),z[2]))
    duplicates=len(pred)-len(set(x[0] for x in pred))
    pairs=align(g,pred,.05);gi={i for i,j in pairs};pj={j for i,j in pairs}
    # Timing-drift candidates are near unmatched events, up to 150 ms.
    ug=[i for i in range(len(g)) if i not in gi];up=[j for j in range(len(pred)) if j not in pj]
    drift=align([g[i] for i in ug],[pred[j] for j in up],.15)
    bins=collections.defaultdict(collections.Counter)
    for i,(t,k) in enumerate(g):
        b=str(min(3,int(4*t/max(dur,1e-9))));bins[b]['gold']+=1
        if i not in gi:bins[b]['missing']+=1
    for j,(t,k) in enumerate(pred):
        b=str(min(3,int(4*t/max(dur,1e-9))));bins[b]['predicted']+=1
        if j not in pj:bins[b]['inserted']+=1
    for i,j in pairs:
        b=str(min(3,int(4*g[i][0]/max(dur,1e-9))))
        if g[i][1]!=pred[j][1]:bins[b]['wrong_type']+=1
        bins[b]['matched']+=1;bins[b]['error_ms']+=abs(g[i][0]-pred[j][0])*1000
    return {'missing':len(g)-len(pairs),'inserted':len(pred)-len(pairs),'wrong_type':sum(g[i][1]!=pred[j][1] for i,j in pairs),
       'duplicates':duplicates,'near_timing_drift':len(drift),'premature':bool(g and (not pred or pred[-1][0]<g[-1][0]-.05)),
       'truncated':p['truncated'],'bins':dict(bins)}
def main():
    manifest=read(OUT/'full_manifest.jsonl');out=OUT/'tracking_error_rows.jsonl'
    with out.open('w') as f:
        for path in sorted((OUT/'full_predictions').glob('*_direct.jsonl')):
            for p in read(path):
                r=manifest[p['index']]['row']
                if r['task']!='joint_list':continue
                f.write(json.dumps({'label':p['label'],'recording_id':r['recording_id'],'duration_s':r['duration_s'],
                                    'index':p['index'],**score(r,p)})+'\n')
if __name__=='__main__':main()
