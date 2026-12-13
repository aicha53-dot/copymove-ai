import unittest
import io
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
from app import api

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app, base_url='http://localhost')
        buf = io.BytesIO()
        Image.new('RGB', (64, 64), (100, 100, 100)).save(buf, format='PNG')
        self.png = buf.getvalue()
        self.headers = {'Content-Type': 'application/octet-stream'}

    def test_interface(self):
        self.assertIn('CopyMove', self.client.get('/').text)

    def test_health(self):
        self.assertEqual(self.client.get('/api/health').status_code, 200)

    def test_image(self):
        response = self.client.post('/api/analyze', content=self.png, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text[:500])
        data = response.json()
        self.assertEqual(data['report']['prediction'], 0)
        self.assertEqual(data['report']['score_correspondances'], 0)
        self.assertTrue(data['mask_png'])
        self.assertTrue(data['overlay_png'])

    def test_invalid(self):
        self.assertEqual(self.client.post('/api/analyze', content=b'not an image', headers=self.headers).status_code, 400)

    def test_empty(self):
        self.assertEqual(self.client.post('/api/analyze', content=b'', headers=self.headers).status_code, 400)

    def test_size(self):
        with patch.object(api, 'MAX_BYTES', 20):
            self.assertEqual(self.client.post('/api/analyze', content=self.png, headers=self.headers).status_code, 413)

    def test_dimensions(self):
        with patch.object(api, 'MAX_PIXELS', 20):
            self.assertEqual(self.client.post('/api/analyze', content=self.png, headers=self.headers).status_code, 413)

    def test_content_type(self):
        self.assertEqual(self.client.post('/api/analyze', content=self.png, headers={'Content-Type':'text/plain'}).status_code, 415)

    def test_origin(self):
        self.assertEqual(self.client.post('/api/analyze', content=self.png, headers={**self.headers, 'Origin':'http://other.invalid'}).status_code, 403)

    def test_host(self):
        self.assertEqual(self.client.get('/', headers={'Host':'other.invalid'}).status_code, 400)

if __name__ == '__main__':
    unittest.main()
