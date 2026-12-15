import unittest
from tools.ksl.hello_sweep import check_frames


def clip(values):
    frames=[]
    for x,y in values:
        pose=[None]*33
        pose[13],pose[15]=[0.,0.],[100.,0.]
        hand=[None]*21
        hand[8]=[x*100,y*100]
        frames.append({'pose':pose,'right_hand':hand})
    return frames


class HelloSweepTests(unittest.TestCase):
    def check(self, values):
        return check_frames(clip(values),lambda f,i:f['pose'][i])['passed']

    def test_sweep_and_speed_duplicates_pass(self):
        self.assertTrue(self.check([(.5,.1),(.7,.1),(1.,.1)]))
        self.assertTrue(self.check([(.5,.1)]*5+[(.7,.1)]*5+[(1.,.1)]*5))

    def test_missing_static_far_and_reverse_reject(self):
        for values in ([],[(.5,.1)]*10,[(.5,1.),(1.,1.)],[(1.,.1),(.5,.1)]):
            self.assertFalse(self.check(values))

    def test_translation_and_scale_invariant(self):
        frames=clip([(.5,.1),(1.,.1)])
        for f in frames:
            for key in ('pose','right_hand'):
                f[key]=[None if p is None else [p[0]*2+500,p[1]*2+200] for p in f[key]]
        self.assertTrue(check_frames(frames,lambda f,i:f['pose'][i])['passed'])

    def test_recognizer_only_blocks_hello_and_exposes_reason(self):
        from tools.ksl import recognize_dtw as rd
        from tools.ksl.test_recognize_dtw import record, line
        for word in ('hello','yes'):
            templates=[{'word':word,'name':str(i),
                        'seq':rd.sequence(record(line((i*.01,0),(i*.01,-.5),20)))} for i in range(2)]
            templates.append({'word':'you','name':'other',
                              'seq':rd.sequence(record(line((1.,0),(1.,-.5),20),curl=1.))})
            model=rd.DTWRecognizer(templates=templates,words=(word,'you'),weights_file=None)
            result=model.predict_sequence(templates[0]['seq'])
            if word=='hello':
                self.assertFalse(result['recognized'])
                self.assertEqual(result['reason'],'hello_sweep_missing')
            else:
                self.assertTrue(result['recognized'])
