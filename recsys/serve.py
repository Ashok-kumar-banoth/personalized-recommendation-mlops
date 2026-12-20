"""Single-process, loopback-only demo and versioned JSON inference API."""
import argparse,json,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from pathlib import Path
from .registry import read_model
from .data import load,fixture

HTML="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Movie recommendation lab</title><style>
body{font:16px system-ui;background:#f4f6fa;color:#14213d;margin:0}main{max-width:850px;margin:auto;padding:48px 20px}header{padding-bottom:20px}h1{font-size:36px;margin:0}p{color:#475569}section{background:white;border:1px solid #dae1eb;border-radius:14px;padding:24px;margin:16px 0}form{display:flex;gap:12px;flex-wrap:wrap;align-items:end}label{display:grid;gap:6px;font-weight:600}input,button{font:inherit;padding:12px;border-radius:8px;border:1px solid #a9b5c6}button{background:#153c70;color:white;border:0;cursor:pointer}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:12px;border-bottom:1px solid #e2e8f0}small{color:#64748b}#status{font-weight:600}
</style><main><header><h1>Movie recommendation lab</h1><p>Temporal implicit-feedback model · CPU inference · research only</p></header>
<section><form id="form"><label>MovieLens user ID<input type="number" min="1" value="1" id="user" required></label><label>Top K<input type="number" min="1" max="100" value="10" id="k" required></label><button>Recommend</button></form><p><small>Try an unknown user ID (e.g. 99999) to see the popularity fallback.</small></p></section>
<section><h2>Recommendations</h2><p id="status" aria-live="polite"></p><table><thead><tr><th>Rank</th><th>Movie</th><th>Score</th></tr></thead><tbody id="rows"></tbody></table><p><small>Scores are not probabilities; previously rated items are excluded for known users.</small></p></section>
<section><h2>Service telemetry</h2><button id="refresh">Refresh counters</button><pre id="stats"></pre></section></main><script>
async function stats(){const r=await fetch('/metrics');document.getElementById('stats').textContent=JSON.stringify(await r.json(),null,2)}
async function recommend(e){if(e)e.preventDefault();let r=await fetch('/recommend?user='+document.getElementById('user').value+'&k='+document.getElementById('k').value),d=await r.json();let rows=document.getElementById('rows');rows.replaceChildren();document.getElementById('status').textContent=r.ok?d.model+' · '+d.route+' · '+d.version:d.error;if(r.ok)d.items.forEach((v,i)=>{let tr=document.createElement('tr');[i+1,v.title,v.score.toFixed(4)].forEach(x=>{let td=document.createElement('td');td.textContent=x;tr.append(td)});rows.append(tr)});stats()}
document.getElementById('form').onsubmit=recommend;document.getElementById('refresh').onclick=stats;recommend();
</script></html>"""

class Service:
    def __init__(self,model,titles,version):
        self.model=model;self.titles=titles;self.version=version
        self.lock=threading.Lock();self.requests=0;self.fallbacks=0;self.errors=0;self.total_ms=0.
    def recommend(self,user,k):
        t=time.perf_counter()
        if user<1:raise ValueError("user must be positive")
        idx=self.model.user_index.get(user)
        fallback=idx is None or not self.model.positives[idx].any() or self.model.name=="popularity"
        ids,scores=self.model.recommend(user,k)
        out={"version":self.version,"model":self.model.name,"route":"popularity" if fallback else "personalized",
             "items":[{"id":int(i),"title":self.titles.get(int(i),str(i)),"score":float(s)} for i,s in zip(ids,scores)]}
        with self.lock:
            self.requests+=1;self.fallbacks+=int(fallback);self.total_ms+=(time.perf_counter()-t)*1000
        return out
    def metrics(self):
        with self.lock:
            return {"version":self.version,"requests":self.requests,"errors":self.errors,
                    "fallback_fraction":self.fallbacks/max(1,self.requests),
                    "mean_inference_ms":self.total_ms/max(1,self.requests)}
def server(service,port=8000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass # Do not retain user IDs in access logs.
        def send(self,body,status=200,ctype="application/json"):
            self.send_response(status);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(body)))
            self.end_headers();self.wfile.write(body)
        def send_json(self,value,status=200):self.send(json.dumps(value).encode(),status)
        def do_GET(self):
            url=urlparse(self.path)
            try:
                if url.path=="/":self.send(HTML.encode(),ctype="text/html; charset=utf-8")
                elif url.path=="/health":self.send_json({"status":"ready","version":service.version})
                elif url.path=="/metrics":self.send_json(service.metrics())
                elif url.path=="/recommend":
                    q=parse_qs(url.query);self.send_json(service.recommend(int(q["user"][0]),int(q.get("k",["10"])[0])))
                else:self.send_json({"error":"Not found"},404)
            except (KeyError,ValueError):
                with service.lock:service.errors+=1
                self.send_json({"error":"Expected positive integer user and k from 1 to 100"},400)
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)
def main():
    p=argparse.ArgumentParser();p.add_argument("--version",required=True);p.add_argument("--artifacts",default="artifacts")
    p.add_argument("--data",default="data/ml-100k");p.add_argument("--fixture",action="store_true");p.add_argument("--port",type=int,default=8000)
    a=p.parse_args();model=read_model(a.artifacts,a.version);_,titles=fixture() if a.fixture else load(a.data)
    print(f"Serving {a.version} at http://127.0.0.1:{a.port}",flush=True)
    server(Service(model,titles,a.version),a.port).serve_forever()
if __name__=="__main__":main()
