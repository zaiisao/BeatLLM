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
 # Recover explicitly typed events even when the model puts several on one
 # line. Keep grammar validity separate from this recoverable score.
 pairs=re.findall(r'(?<![\w.])([-+]?\d+(?:\.\d{1,3})?)\s*[:|,\-]?\s*\(?\s*(DB|B)\b',text,re.I)
 if pairs:
  return sorted({float(t):k.upper() for t,k in pairs if 0<=float(t)<dur}.items()),valid
 ts=sorted({float(m[0]) for m in NUM.finditer(text) if 0<=float(m[0])<dur})
 return [(t,'B') for t in ts] if old else [],valid
