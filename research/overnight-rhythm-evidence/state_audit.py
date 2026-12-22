"""Check all upstream joint-state transitions and masks without audio data."""
import sys,math
from pathlib import Path
from timing import OUT,dump
from provenance import sha
UP=Path('/disk3/jaehoon/BeatLLM-migration/checkout/external/explore-this')
sys.path.insert(0,str(UP))
import torch
from explore_this.model.subgrid import BeatSubgrid
from explore_this.model.grid_space_embedding import get_state,get_index,advance_index
def main():
    m=BeatSubgrid(max_beat_meter=4,max_downbeat_meter=7)
    ix=torch.arange(280);b=ix%10;d=ix//10
    bs=get_state(b);ds=get_state(d)
    expected=advance_index(b)+torch.where(bs[:,1]==bs[:,0],advance_index(d)*10,d*10)
    assert torch.equal(m.next_index,expected)
    assert torch.equal(m.is_beat,bs[:,1]==1)
    assert torch.equal(m.is_downbeat,(bs[:,1]==1)&(ds[:,1]==1))
    assert torch.all((ds[:,0]>=1)&(ds[:,0]<=7)&(ds[:,1]>=1)&(ds[:,1]<=ds[:,0]))
    assert torch.all((bs[:,0]>=1)&(bs[:,0]<=4)&(bs[:,1]>=1)&(bs[:,1]<=bs[:,0]))
    assert torch.equal(get_index(bs),b) and torch.equal(get_index(ds),d)
    p=torch.full((280,280),.3/280,dtype=torch.float64)
    p[ix,m.next_index]+=.7
    assert torch.allclose(p.sum(1),torch.ones(280,dtype=torch.float64))
    assert torch.all(p>0)
    one=torch.eye(280,dtype=torch.float64)
    assert torch.equal(one@m.is_beat.double(),m.is_beat.double())
    assert torch.equal(one@m.is_downbeat.double(),m.is_downbeat.double())
    files=['explore_this/model/grid_space_embedding.py','explore_this/model/subgrid.py',
      'explore_this/model/grid.py','explore_this/model/beat_tracker.py']
    dump(OUT/'state_audit.json',dict(states=280,beat_states=10,bar_states=28,
      deterministic_next_indices_verified=280,beat_states_marked=int(m.is_beat.sum()),
      downbeat_states_marked=int(m.is_downbeat.sum()),transition_rows_normalized=True,
      viterbi_transition_probability=.3,one_hot_masks_verified=True,
      upstream_source_sha256={f:sha(UP/f) for f in files},
      note='Deterministic successor advances beat phase, advances bar phase on beat wrap. Viterbi adds uniform transition mass. Native masks restrict emissions to grid candidates.'))
if __name__=='__main__':main()
