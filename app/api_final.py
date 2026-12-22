"""Single public interface; preserve historical modules and API contracts."""
from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from app import api_v3 as v3

# A separate application object prevents changes to the historical V2/V3 apps
# and their regression tests. Reuse the existing endpoint and middleware objects.
app = FastAPI(title='CopyMove Forensic AI', version='3.1.0',
              description='Prototype académique local de détection et localisation Copy-Move.',
              middleware=list(v3.app.user_middleware))
app.router.routes.extend(r for r in v3.app.router.routes
                         if getattr(r, 'path', '').startswith('/api/'))
CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"

@app.get('/', include_in_schema=False)
def interface():
    return FileResponse(v3.ROOT/'app/index_final.html', media_type='text/html',
                        headers={'Content-Security-Policy': CSP})

@app.get('/v3', include_in_schema=False)
def legacy_alias():
    return RedirectResponse('/', status_code=307)
