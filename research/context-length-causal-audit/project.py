from core import *
from common import setup,restore,EXPECTED,O2,sha
from segments import CKPT
import argparse
def main():
 assert sha(O2)==EXPECTED
 assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
 with torch.inference_mode():build(model,json.loads(PRO.read_text())['panel'])
if __name__=='__main__':main()
