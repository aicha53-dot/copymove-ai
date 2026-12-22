import unittest
from fastapi.testclient import TestClient
from app import api_final, api_v3, api

class TestUnifiedInterface(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api_final.app, base_url='http://localhost')
    def test_home(self):
        r = self.client.get('/')
        self.assertEqual(r.status_code, 200)
        self.assertIn('12 334', r.text)
        self.assertIn('CASIA CMFD', r.text)
        self.assertIn('aria-label="Navigation principale"', r.text)
        self.assertIn('Content-Security-Policy', r.headers)
        self.assertNotIn('Interface V2 historique', r.text)
    def test_alias(self):
        r = self.client.get('/v3', follow_redirects=False)
        self.assertEqual(r.status_code, 307)
        self.assertEqual(r.headers['location'], '/')
        self.assertEqual(self.client.get('/v3').text, self.client.get('/').text)
    def test_routes(self):
        paths = self.client.get('/openapi.json').json()['paths']
        for p in ('/api/v3/analyze','/api/v3/health','/api/v3/metrics'):
            self.assertIn(p, paths)
        self.assertIsNot(api_final.app, api_v3.app)
        self.assertIsNot(api_final.app, api.app)
    def test_security(self):
        self.assertEqual(self.client.get('/', headers={'Host':'evil.example'}).status_code,400)
        self.assertEqual(self.client.post('/api/v3/analyze',headers={'Origin':'https://evil.example','Content-Type':'application/octet-stream'},content=b'a').status_code,403)
        self.assertEqual(self.client.post('/api/v3/analyze',headers={'Content-Type':'application/octet-stream'},content=b'').status_code,400)
