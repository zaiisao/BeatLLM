import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from timing import match,score,EPS
class Matching(unittest.TestCase):
 def test_tolerance(self):
  self.assertEqual(len(match([1.],[1.02],.02)),1)
  self.assertEqual(len(match([1.],[1.0201],.02)),0)
 def test_ambiguous(self):
  self.assertEqual(len(match([0,.04],[.02,.06],.03)),2)
  self.assertEqual(match([0,.05],[.04],.05),[(1,0)])
 def test_empty(self):
  self.assertEqual(score([],[])['beat50']['f'],1)
 def test_subset(self):
  x=score([(1.,'DB')],[(1.,True)])
  self.assertEqual(x['beat50']['f'],1);self.assertEqual(x['downbeat50']['f'],1)
 def test_order(self):
  self.assertEqual(match([0,1],[.01,1.01],.02),[(0,0),(1,1)])
if __name__=='__main__':unittest.main()
