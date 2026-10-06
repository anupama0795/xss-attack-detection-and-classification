"""
app.py - Sentinel/XSS analysis dashboard (Flask).
Run from the project root:  python app.py   ->  http://127.0.0.1:5000
Standard SOC severity coding: red=malicious/high, amber=uncertain/medium,
green=benign/low, blue=info.  (AI briefing via MCP added later.)
"""
import sys
sys.path.insert(0, 'src')
from flask import Flask, request, jsonify, render_template_string
from collections import Counter
from predict import predict
from briefing import run_briefing

app = Flask(__name__)
app.json.sort_keys = False

@app.route('/')
def home():
    return render_template_string(PAGE)

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json(force=True)
    raw = data.get('payloads', '')
    items = [l.strip() for l in raw.splitlines() if l.strip()][:500]
    preds = [predict(p) for p in items]
    mal = [p for p in preds if p['is_malicious']]
    techs = Counter(p['technique'] for p in mal if p.get('technique') and not p['abstain'])
    stats = {'total': len(preds), 'malicious': len(mal), 'benign': len(preds)-len(mal),
             'uncertain': len([p for p in mal if p['abstain']]),
             'xss_pct': round(100*len(mal)/len(preds)) if preds else 0,
             'benign_pct': round(100*(len(preds)-len(mal))/len(preds)) if preds else 0,
             'techniques': dict(techs.most_common())}
    return jsonify({'predictions': preds, 'stats': stats})

@app.route('/briefing', methods=['POST'])
def briefing():
    stats = request.get_json(force=True).get('stats', {})
    return jsonify(run_briefing(stats))

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sentinel / XSS</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
 --blue:#185FA5;--blueL:#E6F1FB;--blueA:#378ADD;--blueD:#042C53;
 --red:#E24B4A;--redBg:#FCEBEB;--redTx:#501313;--redLb:#A32D2D;
 --amber:#EF9F27;--amberBg:#FAEEDA;--amberTx:#633806;--amberLb:#854F0B;
 --green:#639922;--greenBg:#EAF3DE;--greenTx:#173404;--greenLb:#3B6D11;
 --ink:#1A2233;--muted:#5F5E5A;--line:#E7E7E2;--page:#F4F5F7;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font-family:Inter,system-ui,sans-serif;font-size:14px}
.shell{max-width:940px;margin:26px auto;padding:0 16px}
.app{background:#fff;border:1px solid var(--line);border-radius:16px;overflow:hidden}
.hd{display:flex;align-items:center;gap:10px;background:var(--blue);color:#fff;padding:15px 20px}
.hd .nm{font-weight:600;font-size:17px}
.hd .sub{font-size:13px;color:#B5D4F4}
.hd .st{margin-left:auto;font-size:12px;display:flex;align-items:center;gap:6px}
.hd .dot{width:8px;height:8px;border-radius:50%;background:#9FE1CB}
.legend{display:flex;gap:16px;flex-wrap:wrap;padding:9px 20px;border-bottom:1px solid var(--line);font-size:12px;color:var(--muted)}
.legend i{width:9px;height:9px;border-radius:2px;display:inline-block;margin-right:5px}
.body{padding:18px 20px}
.lab{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
textarea{width:100%;margin-top:8px;min-height:120px;border:1px solid var(--line);border-radius:10px;
 padding:12px;font-family:'JetBrains Mono',monospace;font-size:13px;resize:vertical;color:var(--ink)}
textarea:focus{outline:none;border-color:var(--blueA)}
.btns{display:flex;gap:10px;margin-top:12px;align-items:center}
button{font-family:Inter;font-size:14px;font-weight:500;border-radius:9px;padding:10px 18px;cursor:pointer;border:1px solid var(--line);background:#fff;color:var(--ink)}
button.primary{background:var(--blue);border-color:var(--blue);color:#fff}
button.primary:hover{background:#13518e}
button.ghost:hover{background:var(--page)}
#msg{font-size:12px;color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:18px}
.cards .c{border-radius:9px;padding:11px 13px}
.cards .c .k{font-size:12px}
.cards .c .v{font-size:23px;font-weight:600;margin-top:2px}
.c-info{background:var(--blueL)} .c-info .k{color:var(--blue)} .c-info .v{color:var(--blueD)}
.c-mal{background:var(--redBg)} .c-mal .k{color:var(--redLb)} .c-mal .v{color:var(--redTx)}
.c-ben{background:var(--greenBg)} .c-ben .k{color:var(--greenLb)} .c-ben .v{color:var(--greenTx)}
.c-unc{background:var(--amberBg)} .c-unc .k{color:var(--amberLb)} .c-unc .v{color:var(--amberTx)}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:14px}
.panel{border:1px solid var(--line);border-radius:11px;padding:13px 15px}
.panel .pt{font-size:12px;color:var(--muted);margin-bottom:8px}
.donutRow{display:flex;align-items:center;gap:14px}
.donutBox{position:relative;width:104px;height:104px}
.leg{font-size:12px;display:flex;flex-direction:column;gap:8px}
.leg i{width:9px;height:9px;border-radius:2px;display:inline-block;margin-right:6px}
.clf{display:flex;flex-direction:column;gap:9px;font-size:12px}
.clf .r .t{display:flex;justify-content:space-between;margin-bottom:3px}
.clf .bar{height:7px;background:var(--blueL);border-radius:4px;overflow:hidden}
.clf .bar>span{display:block;height:100%;background:var(--blueA);border-radius:4px}
.clf .ens{border-top:1px solid var(--line);padding-top:8px}
.clf .ens .bar>span{background:var(--green)}
.clfsel{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--muted);margin-bottom:10px;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rows{margin-top:14px;border:1px solid var(--line);border-radius:11px;overflow:hidden}
.row{display:flex;align-items:center;gap:12px;padding:11px 14px;border-top:1px solid var(--line);
 border-left:3px solid var(--line);cursor:pointer}
.row:first-child{border-top:none}
.row:hover{background:var(--page)}
.row.sel{background:var(--blueL)}
.row code{flex:1;font-family:'JetBrains Mono',monospace;font-size:12px;word-break:break-all}
.badge{font-size:11px;font-weight:500;padding:3px 10px;border-radius:7px;white-space:nowrap}
.r-high{border-left-color:var(--red)} .b-high{background:var(--redBg);color:var(--redTx)}
.r-med{border-left-color:var(--amber)} .b-med{background:var(--amberBg);color:var(--amberTx)}
.r-low{border-left-color:var(--green)} .b-low{background:var(--greenBg);color:var(--greenTx)}
.obf{font-size:10px;color:var(--blue);border:1px solid #B5D4F4;padding:1px 7px;border-radius:20px}
.brief-load{margin-top:18px;border-radius:12px;padding:18px 20px;background:#15181E;color:#9aa0ab;
 font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:.04em;border:1px solid #262b35}
.brief{margin-top:18px;border-radius:12px;background:#15181E;border:1px solid #262b35;
 border-left:3px solid #F26B3A;overflow:hidden;font-family:'JetBrains Mono',monospace}
.brief-top{display:flex;align-items:center;padding:14px 18px;border-bottom:1px solid #262b35}
.brief-ttl{font-size:12px;font-weight:700;letter-spacing:.22em;text-transform:uppercase}
.brief-x{margin-left:auto;color:#5b6270;cursor:pointer;font-size:18px;line-height:1;padding:0 2px}
.brief-x:hover{color:#9aa0ab}
.brief-sec{padding:14px 18px}
.brief-lbl{font-size:10px;letter-spacing:.18em;color:#6b7280;text-transform:uppercase;margin-bottom:8px}
.brief-txt{font-size:12.5px;line-height:1.7;color:#d6cfc4}
.brief-ft{display:flex;justify-content:space-between;gap:10px;padding:11px 18px;border-top:1px solid #262b35;
 font-size:10.5px;color:#5b6270;letter-spacing:.03em}
@media(max-width:640px){.cards{grid-template-columns:repeat(2,1fr)}.panels{grid-template-columns:1fr}}
</style></head>
<body><div class="shell"><div class="app">

 <div class="hd">
   <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 4v5c0 4.4-3 7.3-7 9-4-1.7-7-4.6-7-9V7z"/><path d="M9 12l2 2 4-4"/></svg>
   <span class="nm">Sentinel / XSS</span><span class="sub">payload analysis</span>
   <span class="st"><span class="dot"></span> model loaded</span>
 </div>

 <div class="legend">
   <span><i style="background:#E24B4A"></i>critical / high</span>
   <span><i style="background:#EF9F27"></i>medium &mdash; review</span>
   <span><i style="background:#639922"></i>low / benign</span>
   <span><i style="background:#378ADD"></i>info</span>
 </div>

 <div class="body">
   <div class="lab">Payloads &mdash; one per line</div>
   <textarea id="inp" placeholder="&lt;img src=x onerror=alert(1)&gt;&#10;javascript:alert(document.cookie)&#10;&lt;p&gt;Hello world&lt;/p&gt;"></textarea>
   <div class="btns">
     <button class="primary" onclick="run()">Analyze</button>
     <button class="ghost" onclick="sample()">Load sample</button>
     <span id="msg"></span>
   </div>
   <div id="out"></div>
 </div>

</div></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
const SAMPLE=['<img src=x onerror=alert(1)>','javascript:alert(document.cookie)',
 '<p>Hello, welcome to my page</p>','<svg/onload=confirm`1`>',
 '"><script>alert(String.fromCharCode(88,83,83))</scr'+'ipt>',
 '<a href="/wiki/Home">Home</a>','%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E'];
function sample(){document.getElementById('inp').value=SAMPLE.join('\n');}
let chart=null,preds=[];
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function run(){
 const t=document.getElementById('inp').value.trim(),msg=document.getElementById('msg');
 if(!t){msg.textContent='Enter at least one payload.';return;}
 msg.textContent='Analyzing\u2026';
 const r=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({payloads:t})});
 const d=await r.json();msg.textContent='';preds=d.predictions;render(d.stats);
}
function sevClass(p){return !p.is_malicious?'low':(p.abstain?'med':'high');}
function render(s){
 const out=document.getElementById('out');
 out.innerHTML=
  `<div id="brief" class="brief-load">AI Security Briefing — analyzing across llama · phi3 · cohere…</div>
   <div class="cards">
     <div class="c c-info"><div class="k">scanned</div><div class="v">${s.total}</div></div>
     <div class="c c-mal"><div class="k">malicious</div><div class="v">${s.malicious}</div></div>
     <div class="c c-ben"><div class="k">benign</div><div class="v">${s.benign}</div></div>
     <div class="c c-unc"><div class="k">uncertain</div><div class="v">${s.uncertain}</div></div>
   </div>
   <div class="panels">
     <div class="panel"><div class="pt">benign vs XSS</div>
       <div class="donutRow"><div class="donutBox"><canvas id="donut"></canvas></div>
         <div class="leg">
           <span><i style="background:#E24B4A"></i>XSS ${s.xss_pct}%</span>
           <span><i style="background:#639922"></i>benign ${s.benign_pct}%</span>
         </div></div>
     </div>
     <div class="panel"><div class="pt">classifier confidence <span style="color:#378ADD">(info)</span></div>
       <div class="clfsel" id="clfsel"></div><div class="clf" id="clf"></div>
     </div>
   </div>
   <div class="rows" id="rows"></div>`;
 if(chart)chart.destroy();
 chart=new Chart(document.getElementById('donut'),{type:'doughnut',
   data:{labels:['XSS','benign'],datasets:[{data:[s.xss_pct,s.benign_pct],backgroundColor:['#E24B4A','#639922'],borderWidth:0}]},
   options:{responsive:true,maintainAspectRatio:false,cutout:'66%',plugins:{legend:{display:false}}}});
 const rows=document.getElementById('rows');
 preds.forEach((p,idx)=>{
   const sev=sevClass(p),map={high:['r-high','b-high'],med:['r-med','b-med'],low:['r-low','b-low']};
   const label=!p.is_malicious?'benign':(p.abstain?'uncertain / novel':p.technique.replace(/_/g,' '));
   const obf=p.obfuscation.is_obfuscated?`<span class="obf">obfuscated</span>`:'';
   const el=document.createElement('div');el.className='row '+map[sev][0];el.dataset.i=idx;
   el.innerHTML=`<code>${esc(p.payload)}</code>${obf}<span class="badge ${map[sev][1]}">${label}</span>`;
   el.onclick=()=>showClf(idx);rows.appendChild(el);
 });
 const first=preds.findIndex(p=>p.is_malicious);showClf(first>=0?first:0);
 loadBriefing(s);
}
async function loadBriefing(s){
 const el=document.getElementById('brief');
 try{
   const r=await fetch('/briefing',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({stats:s})});
   renderBrief(await r.json());
 }catch(e){el.className='brief-load';el.textContent='AI briefing unavailable.';}
}
function renderBrief(b){
 const el=document.getElementById('brief');el.className='brief';
 const BRIGHT={critical:'#FF5C5C',high:'#FF9F45',medium:'#FFC94D',low:'#4FD08A',info:'#9A8CFF'};
 const col=BRIGHT[b.severity]||'#F26B3A';
 el.style.borderLeftColor=col;
 const n=new Date();
 const p=x=>String(x).padStart(2,'0');
 const ts=`${n.getFullYear()}-${p(n.getMonth()+1)}-${p(n.getDate())} ${p(n.getHours())}:${p(n.getMinutes())}:${p(n.getSeconds())}`;
 const src=b.offline?'Sentinel / XSS · MCP offline':'Sentinel / XSS · llama + phi3 + cohere';
 el.innerHTML=
   `<div class="brief-top"><span class="brief-ttl" style="color:${col}">AI Security Briefing</span>`+
   `<span class="brief-x" onclick="document.getElementById('brief').style.display='none'">×</span></div>`+
   `<div class="brief-sec"><div class="brief-lbl">Summary</div><div class="brief-txt">${esc(b.headline)}</div></div>`+
   `<div class="brief-sec" style="padding-top:0"><div class="brief-lbl">Risk Outlook</div><div class="brief-txt">${esc(b.risk_outlook)}</div></div>`+
   `<div class="brief-ft"><span>${src}</span><span>${ts}</span></div>`;
}
function showClf(i){
 if(!preds[i])return;
 document.querySelectorAll('.row').forEach(r=>r.classList.toggle('sel',+r.dataset.i===i));
 const p=preds[i],c=p.classifiers;
 document.getElementById('clfsel').textContent='\u203a '+p.payload;
 let html='';
 for(const name in c){html+=`<div class="r"><div class="t"><span>${name}</span><span style="color:#5F5E5A">${c[name].toFixed(2)}</span></div><div class="bar"><span style="width:${c[name]*100}%"></span></div></div>`;}
 html+=`<div class="r ens"><div class="t"><span style="font-weight:500">Ensemble</span><span style="color:#5F5E5A">${p.ensemble_conf.toFixed(2)}</span></div><div class="bar"><span style="width:${p.ensemble_conf*100}%"></span></div></div>`;
 document.getElementById('clf').innerHTML=html;
}
</script>
</body></html>
"""

if __name__ == '__main__':
    app.run(debug=False, port=5000)