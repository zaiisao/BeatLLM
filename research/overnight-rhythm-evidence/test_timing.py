import unittest
from timing import *
class TimingTests(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(countmatch([0],[.05],.05),1)
        self.assertEqual(countmatch([0],[.05001],.05),0)
        self.assertEqual(f1([],[],.05),1.)
    def test_ambiguous(self):
        self.assertEqual(len(match([0,.06],[.04,.10],.05)),2)
        self.assertEqual(match([0,.04],[.035],.05),[(1,0)])
    def test_downbeat_union(self):
        self.assertEqual(native_events({'beat_frames':[5,10],'downbeat_frames':[10,15]}),
                         [(.1,'B'),(.2,'DB'),(.3,'DB')])
    def test_minimum_error(self):
        self.assertEqual(match([0,.04],[.035],.05),[(1,0)])
        self.assertEqual(match([0,.06],[.04,.10],.05),[(0,0),(1,1)])
    def test_retime(self):
        s=[(1,'B'),(2,'DB')]
        out,ds,n=retime(s,[(1.02,'DB'),(2.04,'B')])
        self.assertEqual([k for _,k in out],['B','DB']);self.assertEqual(n,2)
        self.assertEqual(safe_shift(s,[-2,2],3),s)
    def test_boundary(self):
        self.assertEqual(safe_shift([(1,'B'),(2,'DB')],[1,-1],4),[(1,'B'),(2,'DB')])
        for d in (5,10,20,30):
            ws=windows(d);self.assertEqual(ws[0][2],0);self.assertEqual(ws[-1][3],d)
            self.assertTrue(all(a[3]==b[2] for a,b in zip(ws,ws[1:])))
if __name__=='__main__':unittest.main()
