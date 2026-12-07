"""Checks of attribution mathematics and paired experimental controls, without model downloads."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase2.analysis import integrated_gradients,select_sample,text_conditions,cosine_distances,mask_quality,regions,background_controls,BAND_TOP

class LinearScorer:
    device='cpu'
    text=torch.eye(2)
    scale=torch.tensor(1.)
    def pixels(self,images):
        return torch.tensor(np.asarray([np.asarray(im).transpose(2,0,1)/255 for im in images]),dtype=torch.float32)
    def encode_tensor(self,pixels):
        output=pixels[:,:2].mean((-1,-2))
        return output,output

class AnalysisChecks(unittest.TestCase):
    def test_integrated_gradients_linear_completeness_and_target_sign(self):
        scorer=LinearScorer()
        image=Image.new('RGB',(224,224),(210,30,100))
        reference=Image.new('RGB',(224,224),(100,100,100))
        attr,diagnostic=integrated_gradients(scorer,image,0,steps=16,reference=reference)
        reverse,_=integrated_gradients(scorer,image,1,steps=16,reference=reference)
        expected=(210-30)/(255*224*224)
        np.testing.assert_allclose(attr,expected,atol=1e-8)
        np.testing.assert_allclose(reverse,-attr,atol=1e-8)
        self.assertLess(abs(diagnostic['completeness_residual']),1e-6)

    def test_overlay_controls_preserve_pixels_outside_same_band(self):
        original=Image.new('RGB',(224,224),(50,120,190))
        conditions,mask=text_conditions(original,0)
        self.assertEqual(int(mask.sum()),224*30)
        for name,image in conditions.items():
            np.testing.assert_array_equal(np.asarray(image)[~mask],np.asarray(original)[~mask])
        self.assertTrue(np.all(np.asarray(conditions['blank_band'])[mask]==255))
        self.assertFalse(np.array_equal(conditions['correct_text'],conditions['misleading_text']))

    def test_sample_is_balanced_deterministic_and_nested(self):
        df=pd.DataFrame({'idx':np.arange(80),'group_id':np.repeat(np.arange(4),20)})
        a=select_sample(df,10);b=select_sample(df,10);small=select_sample(a,3)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.groupby('group_id').size().tolist(),[10]*4)
        self.assertTrue(set(small.idx).issubset(a.idx))
        self.assertEqual(small.groupby('group_id').size().tolist(),[3]*4)

    def test_cosine_distance_uses_original_space(self):
        x=np.array([[1.,0.],[2.,0.],[0.,3.],[-1.,0.]])
        d=cosine_distances(x)
        np.testing.assert_allclose(d,d.T)
        np.testing.assert_allclose(np.diag(d),0)
        self.assertAlmostEqual(d[0,1],0)
        self.assertAlmostEqual(d[0,2],1)
        self.assertAlmostEqual(d[0,3],2)

    def test_mask_quality_keeps_largest_component_and_flags_rule(self):
        soft=np.zeros((224,224),np.float32);soft[60:140,70:150]=1;soft[10:12,10:12]=1
        stats,bird=mask_quality(soft)
        self.assertTrue(stats['mask_clean'])
        self.assertEqual(int(bird.sum()),80*80)
        stats,_=mask_quality(np.zeros((224,224),np.float32))
        self.assertFalse(stats['mask_clean'])

    def test_regions_partition_and_controls_match_bird_area(self):
        bird=np.zeros((224,224),bool);bird[150:210,80:140]=True
        parts=regions(bird)
        np.testing.assert_array_equal(parts['bird']|parts['background']|parts['band'],np.ones((224,224),bool))
        self.assertFalse((parts['bird']&parts['band']).any())
        controls=background_controls(bird,np.random.default_rng(0))
        self.assertEqual(len(controls),4)
        for c in controls:
            self.assertFalse(c[BAND_TOP:].any())
            self.assertGreaterEqual(c.sum(),.9*parts['bird'].sum())
            self.assertLessEqual((c&parts['bird']).sum(),.1*parts['bird'].sum())

if __name__=='__main__':unittest.main()
