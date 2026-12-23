"""Hash the audit source and result files after the status writer stops."""
from pathlib import Path
import hashlib
D=Path('experiments/context_length_causal_audit')
S=Path('research/context-length-causal-audit')
def main():
 paths=sorted(p for root in (D,S) for p in root.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS' and not p.name.endswith('.tmp'))
 out=[]
 for p in paths:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
  out.append(h.hexdigest()+'  '+str(p))
 (D/'SHA256SUMS').write_text('\n'.join(out)+'\n')
 print(len(out),'files')
if __name__=='__main__':main()
