"""V3 API contract tests, with synthetic image inputs only."""
import io, unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
from app import api_v3 as v3
from app import api as v2

class TestV3(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(v3.app,base_url='http://localhost')
        b=io.BytesIO(); Image.new('RGB',(96,64),(90,110,130)).save(b,format='PNG'); self.png=b.getvalue()
        self.headers={'Content-Type':'application/octet-stream'}
    def post(self,model='sift',data=None,headers=None,details=False):
        return self.client.post('/api/v3/analyze',params={'model':model,'details':details},content=self.png if data is None else data,headers=self.headers if headers is None else headers)
    def test_interface(self):
        r=self.client.get('/v3'); self.assertEqual(r.status_code,200); self.assertIn('CopyMove Forensic AI',r.text); self.assertIn('Content-Security-Policy',r.headers)
    def test_model_allowlist(self): self.assertEqual(self.post('../weights').status_code,422)
    def test_content_type(self): self.assertEqual(self.post(headers={'Content-Type':'text/plain'}).status_code,415)
    def test_empty(self): self.assertEqual(self.post(data=b'').status_code,400)
    def test_size(self):
        with patch.object(v2,'MAX_BYTES',20): self.assertEqual(self.post().status_code,413)
    def test_origin(self): self.assertEqual(self.post(headers={**self.headers,'Origin':'http://invalid.example'}).status_code,403)
    def test_protocol_drift(self):
        with patch.object(v3,'freeze',side_effect=ValueError('drift')): self.assertEqual(self.post().status_code,503)
    def test_missing_weights(self):
        with patch.object(v3,'freeze',return_value={}),patch.object(v3,'load_frozen',side_effect=ValueError('drift')): self.assertEqual(self.post('M4_42').status_code,503)
    def test_real_sift(self):
        r=self.post(details=True); self.assertEqual(r.status_code,200,r.text[:300]); j=r.json(); self.assertEqual(len(j['models']),1); self.assertEqual(j['report']['prediction'],0); self.assertTrue(j['explanation']['available']); self.assertTrue(j['models'][0]['mask_png'])
    def test_real_m4(self):
        import cv2,base64,numpy as np
        r=self.post('M4_42',details=True); self.assertEqual(r.status_code,200,r.text[:300]); j=r.json(); self.assertEqual(len(j['models']),2); m=j['models'][1]; self.assertEqual(m['report']['modele'],'M4_42'); self.assertTrue(m['gradcam_png']); self.assertIn('limite_validation_finale',m['report'])
        mask=cv2.imdecode(np.frombuffer(base64.b64decode(m['mask_png']),np.uint8),cv2.IMREAD_GRAYSCALE); self.assertEqual(mask.shape,(64,96)); self.assertTrue(np.isin(mask,[0,255]).all())
    def test_invalid_image(self): self.assertEqual(self.post(data=b'not an image').status_code,400)
    def test_metrics_contract(self):
        r=self.client.get('/api/v3/metrics'); self.assertEqual(r.status_code,200,r.text[:300]); self.assertEqual(len(r.json()['rows']),40)
    def test_health(self):
        r=self.client.get('/api/v3/health'); self.assertEqual(r.status_code,200,r.text[:300]); self.assertEqual(r.json()['status'],'ok'); self.assertTrue(all(r.json()['models'].values()))
    def test_all_deep_checkpoints(self):
        for tag in v3.TAGS:
            with self.subTest(tag=tag):
                r=self.post(tag); self.assertEqual(r.status_code,200,r.text[:300]); j=r.json(); self.assertEqual(j['models'][1]['report']['modele'],tag); self.assertTrue(j['models'][1]['mask_png'])
