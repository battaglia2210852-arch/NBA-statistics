"""Exercise the mobile UX in real Chromium at phone widths, using only archived fixture data."""
from pathlib import Path
import html, json, os, re, shutil, subprocess, tempfile

root = Path(__file__).resolve().parents[1] if Path(__file__).parent.name == 'tests' else Path.cwd()
base = (root / 'docs/index.html').read_text(encoding='utf-8') if (root / 'docs/index.html').exists() else (root / 'generated-match-center.html').read_text(encoding='utf-8')
model = (root / 'modello.html').read_text(encoding='utf-8') if Path(__file__).parent.name == 'tests' else (root / 'app-mobile-revised.html').read_text(encoding='utf-8')
data = re.search(r'^const D=(.*);$', base, re.M).group(1)
json.loads(data)
chrome = next((shutil.which(x) for x in ('google-chrome', 'google-chrome-stable','chromium','chromium-browser') if shutil.which(x)), None)
assert chrome, 'Chrome/Chromium not installed'
child_js = r'''
<script>
(async()=>{
 const report={width:innerWidth,checks:[],overflow:[]};
 const q=s=>document.querySelector(s),visible=s=>{const e=q(s);return e&&e.getClientRects().length>0&&getComputedStyle(e).visibility!=="hidden"};
 const check=(v,name)=>{if(!v)throw Error(name);report.checks.push(name)};
 const visit=k=>{const b=q('#tabs>button[data-view="'+k+'"]');check(b&&visible('#tabs>button[data-view="'+k+'"]'),'nav '+k);b.click();check(q('#view').dataset.view===k,'view '+k)};
 const screen=k=>{q('.mobile-risk-nav button[data-screen="'+k+'"]').click();check(q('#view').dataset.riskScreen===k,'risk '+k)};
 const overflow=(name)=>{const w=document.documentElement.scrollWidth;if(w>innerWidth+3){const offenders=[...document.querySelectorAll('#view *')].filter(e=>e.getBoundingClientRect().right>innerWidth+3&&getComputedStyle(e).display!=='none'&&!e.closest('.matrix,.ovx,.stat-table,.mobile-table-scroll,.mx-fixtures,.mx-match-tabs,.mx-primary-tabs,.mx-secondary-tabs')).slice(0,7).map(e=>[e.tagName,e.className?.baseVal??String(e.className),Math.round(e.getBoundingClientRect().right)]);report.overflow.push({name,w,offenders})}};
 try{
  check(innerWidth<=760&&innerWidth>=315,'phone media query');check(visible('#mobile-risk-result')===null||q('#view').dataset.view==='gare','home rendered');
  check(visible('.mobile-status-toggle'),'status button');q('.mobile-status-toggle').click();check(q('header').getAttribute('data-status-open')==='true','status open');q('.mobile-status-toggle').click();
  overflow('home');visit('risk');check(visible('#mobile-risk-budget')&&visible('#go-run')&&!visible('#mobile-risk-result'),'plan only');
  overflow('risk plan');q('.mobile-risk-advanced-toggle').click();check(q('.mobile-risk-advanced-toggle').getAttribute('aria-expanded')==='true','advanced toggle');
  screen('results');check(visible('#mobile-risk-result')&&!visible('#go-run')&&!visible('#mobile-risk-budget'),'results only');overflow('results');
  screen('sim');check(visible('#go-openSim')&&!visible('#mobile-risk-result'),'simulation only');overflow('sim');
  screen('ledger');check(visible('#mobile-risk-ledger')&&visible('#mobile-risk-plan')&&!visible('#go-run')&&visible('.mobile-risk-legacy'),'ledger and tools');overflow('ledger');
  screen('plan');const min=q('#go-minProb');const old=min.value;min.value=old==='70'?'75':'70';min.dispatchEvent(new Event('input',{bubbles:true}));screen('results');screen('plan');check(q('#go-minProb').value!==old,'inputs retained across screens');
  if(innerWidth===390){q('#go-run').click();for(let i=0;i<100&&q('#go-run').disabled;i++)await new Promise(r=>setTimeout(r,80));check(q('#view').dataset.riskScreen==='results','calculate navigates to results');check(q('#go-result').textContent.length>20,'calculated or explicit notice');overflow('calculated')}
  visit('consigli');overflow('events');visit('ver');overflow('verification');visit('reg');overflow('wallet');
  q('#tabs>.mobile-more-toggle').click();check(visible('.mobile-more-menu')&&visible('.mobile-more-menu button[data-view="stat"]'),'more sheet');q('.mobile-more-menu button[data-view="stat"]').click();check(q('#view').dataset.view==='stat','statistics from more');overflow('statistics');
  for(const key of ['news','oltre']){q('#tabs>.mobile-more-toggle').click();q('.mobile-more-menu button[data-view="'+key+'"]').click();check(q('#view').dataset.view===key,'more '+key);overflow(key)}
  visit('gare');const m=q('.mc');if(m){m.click();check(q('#view').dataset.view==='match','match detail');overflow('match');const labels=[...document.querySelectorAll('.mx-match-tabs button')].map(b=>b.textContent);for(const label of labels){const b=[...document.querySelectorAll('.mx-match-tabs button')].find(x=>x.textContent===label);if(b){b.click();check(q('#view').dataset.view==='match','match '+label);overflow('match '+label)}}}
  check(report.overflow.length===0,'no page-level horizontal overflow');report.pass=true;
 }catch(e){report.pass=false;report.error=String(e)}
 parent.postMessage({mobileUI:report},'*');
})();
</script>'''
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    # Put the page near its assets when run in CI; the test uses no external services.
    doc_dir=root/'docs' if (root/'docs').exists() else root
    child=doc_dir/'.mobile-ui-smoke.html'
    try:
        child.write_text('<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><style>[hidden]{display:none!important}</style></head><body>'+model.replace('__DATI__',data,1)+child_js+'</body></html>',encoding='utf-8')
        parent=tmp/'index.html'
        parent.write_text('<!doctype html><meta charset="utf-8"><pre id="result">WAIT</pre><script>const reports=[];addEventListener("message",e=>{if(e.data.mobileUI){reports.push(e.data.mobileUI);document.getElementById("result").textContent=JSON.stringify(reports)}});</script>'+''.join(f'<iframe style="width:{w}px;height:844px;border:0" src="{child.as_uri()}"></iframe>' for w in (320,390,430)),encoding='utf-8')
        cmd=[chrome,'--headless=new','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--allow-file-access-from-files','--disable-background-networking','--virtual-time-budget=25000','--user-data-dir='+str(tmp/'profile'),'--dump-dom',parent.as_uri()]
        res=subprocess.run(cmd,capture_output=True,text=True,timeout=140)
        m=re.search(r'<pre id="result">(.*?)</pre>',res.stdout,re.S)
        assert res.returncode==0 and m, f'Chromium failed: {res.stderr[-1500:]}'
        reports=json.loads(html.unescape(m.group(1)))
        print(json.dumps(reports,indent=2,ensure_ascii=False))
        assert sorted(x['width'] for x in reports)==[320,390,430], 'Missing phone sizes'
        assert all(r['pass'] for r in reports), 'Mobile UI regression'
    finally:
        child.unlink(missing_ok=True)
