"""Input validation, sample attribution and transparent exported scores."""
from pathlib import Path
import io, unittest
from PIL import Image
from app_support import decode_image, load_samples, create_report
from inference import rank_scores, read_config

ROOT=Path(__file__).resolve().parent

class SupportTests(unittest.TestCase):
    def test_valid_image_and_invalid_input(self):
        raw=io.BytesIO(); Image.new('RGB',(16,18),'green').save(raw,format='PNG')
        self.assertEqual(decode_image(raw.getvalue()).size,(16,18))
        with self.assertRaises(ValueError): decode_image(b'not an image')
        with self.assertRaises(ValueError): decode_image(b'')
        with self.assertRaises(ValueError): decode_image(b'x'*(10*1024*1024+1))
        animated=io.BytesIO(); Image.new('RGB',(5,5)).save(animated,format='GIF')
        with self.assertRaises(ValueError): decode_image(animated.getvalue())

    def test_sample_integrity_matches_model_labels(self):
        labels=read_config(ROOT/'model_config.json')['class_labels']
        examples=load_samples(ROOT/'samples')
        self.assertEqual(len(examples),3)
        for x in examples:
            self.assertIn(x['label'],labels)
            self.assertEqual(x['license'],'CC BY-SA 3.0')
            self.assertTrue(x['source'].startswith('https://github.com/spMohanty/'))

    def test_report_preserves_mismatch_and_raw_scores(self):
        labels=['Potato - Healthy','Corn - Common Rust','Potato - Early Blight']
        result=rank_scores(labels,[.003,.725,.272],'Potato')
        report=create_report(result,'Potato',0.234,'leaf.jpg')
        self.assertIn('Potato - Early Blight (27.2%)',report)
        self.assertIn('Corn - Common Rust (72.5%)',report)
        self.assertIn('Inconclusive result',report)
        self.assertIn('0.234 s',report)

if __name__=='__main__': unittest.main()
