"""Parse documented Chartink-style alerts; offline import, not public server."""
from engine import symbols

def parse_payload(payload):
    if not isinstance(payload,dict) or 'stocks' not in payload: raise ValueError('Expected JSON object containing stocks')
    value=payload['stocks']; raw=','.join(value) if isinstance(value,list) and all(isinstance(x,str) for x in value) else value
    if not isinstance(raw,str): raise ValueError('Invalid stocks field')
    return symbols(raw)

# Optional local receiver. Expose only via an authenticated HTTPS reverse proxy.
import json,os,hmac
from datetime import datetime
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import sqlite3
DB=Path(__file__).resolve().parent/'local_data'/'alerts.sqlite'

def store_alert(payload,received=None):
    names=parse_payload(payload); received=received or datetime.now(ZoneInfo('Asia/Kolkata')); DB.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB) as db:
        db.execute('CREATE TABLE IF NOT EXISTS alerts(received TEXT,symbol TEXT,PRIMARY KEY(received,symbol))'); db.executemany('INSERT OR IGNORE INTO alerts VALUES(?,?)',[(received.isoformat(),s) for s in names])
    return len(names)

def alerts_on(day):
    if not DB.exists(): return []
    with sqlite3.connect(DB) as db:
        return [r[0] for r in db.execute('SELECT DISTINCT symbol FROM alerts WHERE substr(received,1,10)=? ORDER BY symbol',(str(day),))]

if __name__=='__main__':
    secret=os.getenv('ABMS_WEBHOOK_SECRET','')
    if len(secret)<32 or not secret.isalnum(): raise SystemExit('Set ABMS_WEBHOOK_SECRET to at least 32 random alphanumeric characters.')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass # never log secret URL
        def do_POST(self):
            if not hmac.compare_digest(self.path,'/chartink/'+secret): self.send_error(404); return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=65536: raise ValueError('Invalid body size')
                count=store_alert(json.loads(self.rfile.read(n)))
                self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps({'accepted':count}).encode())
            except Exception: self.send_error(400,'Invalid alert')
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('Local Chartink receiver at 127.0.0.1:8765. Configure a private HTTPS reverse proxy separately; do not publish secrets.')
    server.serve_forever()
