"""Live Streamlit integration smoke test; skips when shared model is not installed."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest
from inference import read_config,rank_scores
ROOT=Path(__file__).resolve().parent

@unittest.skipUnless((ROOT/'model/classifier.keras').is_file(),'original model not installed')
class AppWorkflowTests(unittest.TestCase):
    def test_sample_crop_mismatch_reset_and_analyze(self):
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=75).run()
        self.assertFalse(at.exception)
        self.assertTrue(at.button(key='analyze').disabled)
        at.button(key='sample_healthy-potato').click().run()
        self.assertFalse(at.exception)
        saved=at.session_state['leaf_analysis'];self.assertGreater(saved['inference_seconds'],0)
        labels=read_config(ROOT/'model_config.json')['class_labels']
        self.assertEqual(rank_scores(labels,saved['scores'])['top']['condition'],'Healthy')
        self.assertTrue(any('Overall model matches the dataset label' in m.value for m in at.markdown))
        self.assertEqual(at.selectbox(key='known_crop').value,'Auto-detect crop')
        at.selectbox(key='known_crop').select('Corn').run()
        self.assertFalse(at.exception)
        self.assertTrue(any('Crop mismatch' in m.value and 'Healthy' in m.value for m in at.markdown))
        self.assertEqual(saved['scores'],at.session_state['leaf_analysis']['scores'])
        at.button(key='reset').click().run()
        self.assertFalse(at.exception);self.assertTrue(at.button(key='analyze').disabled)
        self.assertIsNone(at.session_state['sample_id'])
        self.assertEqual(at.selectbox(key='known_crop').value,'Auto-detect crop')
        self.assertFalse('leaf_analysis' in at.session_state)
        at.button(key='sample_corn-rust').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(rank_scores(labels,at.session_state['leaf_analysis']['scores'])['top']['condition'],'Common Rust')
        at.button(key='analyze').click().run()
        self.assertFalse(at.exception); self.assertTrue('leaf_analysis' in at.session_state)

if __name__=='__main__': unittest.main()
