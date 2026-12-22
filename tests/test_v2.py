"""Contrats V2. Le checkpoint synthétique ne mesure aucune performance scientifique."""
import io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient
from app import api, analysis_v2 as v2

class TestV2(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(api.app,base_url='http://localhost')
        b=io.BytesIO();Image.new('RGB',(64,64),(100,100,100)).save(b,format='PNG');self.png=b.getvalue()
        self.headers={'Content-Type':'application/octet-stream'}
    def post(self,q): return self.client.post('/api/analyze?'+q,content=self.png,headers=self.headers)
    def test_details(self):
        r=self.post('model=sift&details=true');self.assertEqual(r.status_code,200,r.text[:300]);d=r.json()
        self.assertEqual(d['explanation']['accepted'],d['report']['score_correspondances']);self.assertEqual(sum(d['preprocessing']['histogram']),4096);self.assertEqual(len(d['preprocessing']['images']),6)
    def test_unknown_model(self): self.assertEqual(self.post('model=unknown').status_code,422)
    def test_missing_weights(self):
        with patch.object(v2,'unet_available',return_value=False): self.assertEqual(self.post('model=unet').status_code,503)
    def test_science(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(api,'ROOT',Path(d)):
                r=self.client.get('/api/science');self.assertEqual(r.status_code,200);self.assertEqual(r.json()['metrics'],[])
    def test_unet_and_compare(self):
        import torch
        from src import pipeline as pl
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'models').mkdir();ck=root/'models/unet_rgb.pth';cfg={'checkpoint':ck.name,'mode':'rgb','size':256,'manifest_sha256':'synthetic','image_threshold':.38536596298217773,'pixel_threshold':.4}
            torch.manual_seed(42);torch.save({'weights':pl.UNet().state_dict(),**{k:cfg[k] for k in ('mode','size','manifest_sha256')}},ck)
            cfg['checkpoint_sha256']=pl.sha256(ck);(root/'models/pipeline_config.json').write_text(json.dumps(cfg))
            v2.load_unet.cache_clear()
            try:
                with patch.object(api,'ROOT',root):
                    r=self.post('model=compare');self.assertEqual(r.status_code,200,r.text[:300]);models=r.json()['models'];self.assertEqual([m['report']['modele'] for m in models],['SIFT + RANSAC','U-Net RGB'])
                    model,config,device=v2.load_unet(root);score,pred,mask,_=pl.infer(np.full((64,64,3),100,np.uint8),model,config,device)
                    self.assertAlmostEqual(models[1]['report']['score_image'],score);self.assertEqual(models[1]['report']['prediction'],pred)
                    import base64,cv2
                    actual=cv2.imdecode(np.frombuffer(base64.b64decode(models[1]['mask_png']),np.uint8),cv2.IMREAD_GRAYSCALE)
                    np.testing.assert_array_equal(actual,mask*255)
            finally:v2.load_unet.cache_clear()
    def test_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'models').mkdir();(root/'models/unet_rgb.pth').write_bytes(b'bad');(root/'models/pipeline_config.json').write_text(json.dumps({'checkpoint':'unet_rgb.pth','mode':'rgb','checkpoint_sha256':'wrong'}));v2.load_unet.cache_clear()
            try:
                with self.assertRaises(ValueError):v2.load_unet(root)
            finally:v2.load_unet.cache_clear()
