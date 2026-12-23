"""Retain emitted times for continuous matching; retain historical validity."""
import re
from score import parse as historical
NUM=re.compile(r'(?<![\w.])[-+]?\d+(?:\.\d{1,3})?(?![\w.])')
TYPED=re.compile(r'^\s*([-+]?\d+(?:\.\d{1,3})?)\s*(?:(?::|,)\s*|\s*)\(?\s*(DB|B)\s*\)?\s*$',re.I)
def parse_cont(text,dur,task,eos=True):
 old,valid=historical(text,dur,task,eos)
 if text.strip().upper()=='NONE':return [],valid
 if task!='joint_list':
  ts=sorted({float(m[0]) for m in NUM.finditer(text) if 0<=float(m[0])<dur})
  return [(t,'DB' if task=='downbeat_list' else 'B') for t in ts],valid
 lines=[x.strip() for x in text.splitlines() if x.strip()]
 matches=[TYPED.fullmatch(x) for x in lines]
 if matches and all(matches):
  return sorted({float(m[1]):m[2].upper() for m in matches if 0<=float(m[1])<dur}.items()),valid
 # For malformed lines keep the historical recovery rule, but recover original
 # timestamp precision when a typed line supplied that timestamp.
 byframe={}
 for line in lines:
  m=TYPED.fullmatch(line)
  if m and 0<=float(m[1])<dur:byframe[int(float(m[1])*50+.5)]=(float(m[1]),m[2].upper())
 return sorted(byframe.get(round(t*50),(t,k)) for t,k in old),valid
