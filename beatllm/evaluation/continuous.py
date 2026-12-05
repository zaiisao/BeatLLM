"""Continuous-time event matching against unquantized reference seconds."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class ContinuousScore:
    precision: float
    recall: float
    f1: float
    matches: int
    predicted: int
    reference: int
    errors_s: tuple[float, ...]

def match_seconds(reference: Sequence[float], predicted: Sequence[float], tolerance_s: float) -> ContinuousScore:
    """Maximum-cardinality monotone matching, then minimum total absolute error."""
    if tolerance_s < 0: raise ValueError('tolerance must be nonnegative')
    ref=sorted(float(x) for x in reference); pred=sorted(float(x) for x in predicted)
    dp=[[(0,0,()) for _ in range(len(ref)+1)] for _ in range(len(pred)+1)]
    for i in range(1,len(pred)+1):
        for j in range(1,len(ref)+1):
            choices=[dp[i-1][j],dp[i][j-1]]
            e=abs(pred[i-1]-ref[j-1])
            if e <= tolerance_s:
                n,c,errs=dp[i-1][j-1];choices.append((n+1,c-e,errs+(e,)))
            dp[i][j]=max(choices,key=lambda x:(x[0],x[1]))
    n,_,errors=dp[-1][-1]
    p=n/len(pred) if pred else float(not ref);r=n/len(ref) if ref else float(not pred)
    return ContinuousScore(p,r,2*p*r/(p+r) if p+r else 0.0,n,len(pred),len(ref),errors)
