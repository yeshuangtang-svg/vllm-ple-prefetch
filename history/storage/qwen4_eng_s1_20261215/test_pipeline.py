# SPDX-License-Identifier: Apache-2.0
"""Exercise the CPU producer with real C++ reuse and in-memory I/O.
Run after building reuse.so, no weights or CUDA required.
"""
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import time
import pipeline

class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(1488)
        self.table=self.rng.integers(-32768,32768,(5003,128),dtype='h')
        self.stage=SimpleNamespace(_fds={'table':55})
        self.n=0
    def read(self,fds,pos,size,dest):
        self.assertTrue((fds==55).all())
        self.assertEqual(len(fds),len(pos))
        self.assertEqual(size,256)
        self.assertTrue(((pos-4096)%size==0).all())
        self.n+=len(pos)
        dest.reshape(-1,128)[:len(pos)]=self.table[(pos-4096)//size]
    def compare(self,mode,a,step):
        dst=np.full((len(a),2048),-1,dtype='h')
        flags=np.zeros(8,dtype='i')
        self.n=0
        with patch.object(pipeline.eng_spans,'batch_read_spans',self.read), ThreadPoolExecutor(1) as ex:
            task=ex.submit(pipeline.producer,mode,self.stage,a,dst,flags,step,self.table)
            t=time.monotonic()
            try:
                for lo in range(0,len(a),step):
                    while flags[0]<lo+step:
                        if task.done():task.result()
                        if time.monotonic()-t>5:self.fail('reader stalled')
                        time.sleep(.0001)
                    np.testing.assert_array_equal(dst[lo:lo+step],self.table[a[lo:lo+step]].reshape(step,2048))
                    flags[1]=lo+step
                    if mode=='direct':self.assertEqual(flags[0],lo+step)
                    flags[2]=lo+step
                stats=task.result(timeout=2)
            finally:flags[3]=1
        want=np.unique(a).size if mode=='reuse' else sum(np.unique(x).size for x in np.split(a,len(a)//step)) if mode=='compact' else a.size
        self.assertEqual(stats['submitted_rows'],want)
        self.assertEqual(self.n,want)
    def test_boundaries(self):
        for step in (1,17,128,512,4096):
            a=self.rng.integers(0,len(self.table),(step*4,16),dtype='int64')
            a[0,:2]=0,len(self.table)-1
            a[step:2*step]=a[:step]
            a[3*step:]=a[0]
            for m in ('reuse','compact','direct','stream'):
                with self.subTest(step=step,mode=m):self.compare(m,a,step)
    def test_unique(self):
        a=np.arange(4096,dtype='int64').reshape(256,16)
        self.compare('reuse',a,64)
    def test_identical(self):
        a=np.full((128,16),5002,dtype='int64')
        self.compare('reuse',a,8)
    def test_io_error(self):
        a=self.rng.integers(0,100,(64,16),dtype='int64')
        flags=np.zeros(8,dtype='i')
        dst=np.zeros((len(a),2048),dtype='h')
        with patch.object(pipeline.eng_spans,'batch_read_spans',side_effect=OSError('test fault')):
            with self.assertRaises(OSError):pipeline.producer('reuse',self.stage,a,dst,flags,16,self.table)
        self.assertEqual(flags[0],len(a))
        np.testing.assert_array_equal(dst,self.table[a].reshape(len(a),2048))

if __name__=='__main__':unittest.main(verbosity=2)
