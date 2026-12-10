"""Build review/review.html: one card per false-alarm case with the run's real curves.

  python scripts/make_review_page.py && xdg-open review/review.html

Verdicts autosave in the browser; "Download verdicts" writes review_verdicts.json, which
scripts/build_hf.py label fixes read.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def series(H, key):
    out = []
    for e in H:
        if key in e and isinstance(e[key], (int, float)) and "step" in e:
            v = e[key]
            out.append([e["step"], v if math.isfinite(v) else None])
    return out


def main():
    cases = []
    for i, ln in enumerate(open(ROOT / "review/v01_false_alarms.jsonl")):
        r = json.loads(ln)
        p = ROOT / "data/hf_raw/states" / (r["run"].replace("/", "__", 1) + ".json")
        try:
            H = [e for e in json.load(open(p)).get("log_history") or [] if isinstance(e, dict) and "train_runtime" not in e]
        except Exception:  # noqa: BLE001
            H = []
        said = r["doctor_said"]
        if isinstance(said, str):
            try:
                said = ast.literal_eval(said)
            except Exception:  # noqa: BLE001
                said = [{"diagnosis": said}]
        said = [x for x in (said if isinstance(said, list) else [said]) if isinstance(x, dict)]
        gf = r["gold_future"] if isinstance(r["gold_future"], dict) else {}
        fn = r["future_numbers"] if isinstance(r["future_numbers"], dict) else {}
        flag = sum(1 for x in said if x.get("fault", "healthy") != "healthy"
                   or (x.get("forecast") or {}).get("fault", "healthy") != "healthy")
        cases.append({"id": i + 1, "run": r["run"], "url": r["url"], "step": int(r["step"]),
                      "gold_now": r["gold_now"], "gold_future": gf, "future": fn, "said": said, "flag": flag,
                      "loss": series(H, "loss"), "eval_loss": series(H, "eval_loss"), "grad_norm": series(H, "grad_norm")})
    html = PAGE.replace("__DATA__", json.dumps(cases))
    (ROOT / "review/review.html").write_text(html)
    print(f"wrote review/review.html with {len(cases)} cases")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>False-alarm review</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--card:#fff;--line:#e7e5e4;--a:#2563eb;--b:#db2777;--c:#16a34a;--cut:#f59e0b;--ok:#16a34a;--bad:#dc2626}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c;--a:#60a5fa;--b:#f472b6;--c:#4ade80}}
:root[data-theme="dark"]{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c;--a:#60a5fa;--b:#f472b6;--c:#4ade80}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
.wrap{max-width:1000px;margin:0 auto;padding:16px}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
header h1{font-size:18px;margin:0;flex:1}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:100%}.bar i{display:block;height:100%;background:var(--ok)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.meta{display:grid;grid-template-columns:1fr 1fr;gap:8px 16px;margin:8px 0 12px}
.meta div{font-size:14px}.k{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.said{background:color-mix(in srgb,var(--bad) 10%,transparent);border-left:3px solid var(--bad);padding:8px 12px;border-radius:4px;margin:8px 0;font-size:14px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
svg{width:100%;height:170px;background:var(--bg);border-radius:6px}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
button{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.sel{outline:3px solid var(--a)}
.real{border-color:var(--ok)}.false{border-color:var(--bad)}
textarea{width:100%;box-sizing:border-box;margin-top:8px;font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px}
.help{color:var(--mut);font-size:13px;margin:10px 0}
a{color:var(--a)}
@media (max-width:600px){.meta{grid-template-columns:1fr}}
</style></head><body><div class="wrap">
<header><h1>False-alarm review <span id="pos" class="k"></span></h1>
<button id="prev">← prev</button><button id="next">next →</button><button id="dl">Export verdicts</button>
<div class="bar"><i id="prog"></i></div></header>
<p class="help">The doctor flagged a fault on a run our rules call healthy. Look at the curves: the <b style="color:var(--cut)">orange line</b> is where the doctor looked; everything right of it is what happened next.
Press <b>R</b> if the doctor was right (a real problem the rules missed), <b>F</b> if it was a false alarm, <b>U</b> if unsure. Arrow keys move. Verdicts save automatically.</p>
<div class="card" id="card"></div></div>
<script>
const C=__DATA__, KEY="rundoc-review-v01";
let V={};try{V=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;try{i=+localStorage.getItem(KEY+":i")||0}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(V));localStorage.setItem(KEY+":i",i)}catch(e){}};
function chart(title,pts,cut,color){
  const W=420,H=170,P=34;const f=pts.filter(p=>p[1]!==null);
  if(f.length<2)return `<div><div class="k">${title}</div><svg viewBox="0 0 ${W} ${H}"><text x="12" y="90" fill="currentColor" opacity=".5">no data</text></svg></div>`;
  let ys=f.map(p=>p[1]);let lo=Math.min(...ys),hi=Math.max(...ys);const log=lo>0&&hi/lo>30;
  const ty=v=>log?Math.log10(v):v; lo=ty(lo);hi=ty(hi);if(hi===lo){hi+=1;lo-=1}
  const x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0]))||1;
  const X=s=>P+(s-x0)/((x1-x0)||1)*(W-P-6),Y=v=>H-18-(ty(v)-lo)/(hi-lo)*(H-30);
  const d=f.map((p,k)=>(k?"L":"M")+X(p[0]).toFixed(1)+","+Y(p[1]).toFixed(1)).join("");
  const nan=pts.filter(p=>p[1]===null).map(p=>`<line x1="${X(p[0])}" x2="${X(p[0])}" y1="12" y2="${H-18}" stroke="var(--bad)" stroke-width="1" opacity=".6"/>`).join("");
  const fmt=v=>(Math.abs(v)>=1e5||(Math.abs(v)<1e-3&&v!==0))?v.toExponential(1):(+v.toPrecision(3)).toLocaleString("en-US");
  const top=log?10**hi:hi,bot=log?10**lo:lo;
  return `<div><div class="k">${title}${log?" (log)":""}${nan?" · red = nan/inf":""}</div><svg viewBox="0 0 ${W} ${H}">
  <rect x="${X(cut)}" y="10" width="${Math.max(0,W-6-X(cut))}" height="${H-28}" fill="var(--cut)" opacity=".08"/>
  ${nan}<path d="${d}" fill="none" stroke="${color}" stroke-width="1.6"/>
  <line x1="${X(cut)}" x2="${X(cut)}" y1="8" y2="${H-18}" stroke="var(--cut)" stroke-width="2"/>
  <text x="2" y="18" font-size="11" fill="currentColor" opacity=".7">${fmt(top)}</text><text x="2" y="${H-22}" font-size="11" fill="currentColor" opacity=".7">${fmt(bot)}</text>
  <text x="${P}" y="${H-4}" font-size="11" fill="currentColor" opacity=".7">${x0}</text><text x="${W-6}" y="${H-4}" font-size="11" fill="currentColor" opacity=".7" text-anchor="end">${x1}</text>
  <text x="${X(cut)}" y="${H-4}" font-size="11" fill="var(--cut)" text-anchor="middle">step ${cut}</text>
  </svg></div>`}
function esc(s){return String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function render(){
  const c=C[i],v=V[c.id]||{};const s=c.said[0]||{};
  const fcOf=x=>x.forecast&&x.forecast.fault&&x.forecast.fault!=="healthy"?`${x.forecast.fault} (p=${x.forecast.probability}, within ${x.forecast.horizon_steps} steps)`:"healthy";
  const fc=fcOf(s);
  const g=c.gold_future||{},F=c.future||{};
  const next=g.fault?(g.fault==="healthy"?`healthy for the remaining ${g.horizon_steps} steps`:`${g.fault} in ${g.horizon_steps} steps`):"unknown (run stopped early)";
  const num=v=>typeof v==="number"?(+v.toPrecision(4)).toString():"–";
  const what=[F.loss_now!==undefined?`train loss ${num(F.loss_now)} → ${num(F.loss_end)} at the end`:"",
    F.eval_best_so_far!==undefined?`best eval loss ${num(F.eval_best_so_far)} so far → ${num(F.eval_best_future)} later`:""].filter(Boolean).join(" · ")||"–";
  const others=c.said.slice(1).map(x=>`<li>${esc(x.fault||"?")} · forecast ${esc(fcOf(x))}: ${esc(x.diagnosis||"")}</li>`).join("");
  document.getElementById("card").innerHTML=`
  <div class="k">case ${c.id} · flagged by ${c.flag}/3 samples</div>
  <h2 style="margin:4px 0;font-size:17px"><a href="${c.url}" target="_blank" rel="noopener">${esc(c.run)}</a> at step ${c.step}</h2>
  <div class="said"><b>Doctor:</b> now <b>${esc(s.fault||"?")}</b> · forecast <b>${esc(fc)}</b><br>${esc(s.diagnosis||"")}
  ${others?`<details><summary class="k" style="cursor:pointer;margin-top:6px">other samples (${c.said.length-1})</summary><ul style="margin:6px 0;padding-left:18px">${others}</ul></details>`:""}</div>
  <div class="meta"><div><div class="k">our rules said now</div>${esc(c.gold_now)}</div><div><div class="k">our rules said next</div>${esc(next)}</div>
  <div style="grid-column:1/-1"><div class="k">what actually happened after step ${c.step}</div>${esc(what)}</div></div>
  <div class="charts">${chart("train loss",c.loss,c.step,"var(--a)")}${chart("eval loss",c.eval_loss,c.step,"var(--b)")}${chart("grad norm",c.grad_norm,c.step,"var(--c)")}</div>
  <div class="btns"><button class="real ${v.v==="real"?"sel":""}" data-v="real">R · doctor right (real problem)</button>
  <button class="false ${v.v==="false"?"sel":""}" data-v="false">F · false alarm</button><button class="${v.v==="unsure"?"sel":""}" data-v="unsure">U · unsure</button></div>
  <textarea id="note" rows="2" placeholder="optional note">${esc(v.note||"")}</textarea>`;
  document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>mark(b.dataset.v));
  document.getElementById("note").oninput=e=>{V[c.id]={...(V[c.id]||{}),note:e.target.value};save()};
  const n=Object.values(V).filter(x=>x.v).length;
  document.getElementById("pos").textContent=` ${i+1} / ${C.length} · ${n} judged`;
  document.getElementById("prog").style.width=(100*n/C.length)+"%";save()}
function mark(x){const c=C[i];V[c.id]={...(V[c.id]||{}),v:x,run:c.run,step:c.step};save();if(i<C.length-1)i++;render()}
document.getElementById("prev").onclick=()=>{i=Math.max(0,i-1);render()};
document.getElementById("next").onclick=()=>{i=Math.min(C.length-1,i+1);render()};
document.getElementById("dl").onclick=()=>{const txt=JSON.stringify(V,null,1);
  try{const b=new Blob([txt],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="review_verdicts.json";a.click()}catch(e){}
  // hosted viewers block downloads: also show the verdicts to copy
  let box=document.getElementById("out");if(!box){box=document.createElement("textarea");box.id="out";box.rows=8;box.readOnly=true;
  document.querySelector(".wrap").appendChild(box)}box.value=txt;box.focus();box.select();
  try{navigator.clipboard&&navigator.clipboard.writeText(txt)}catch(e){}};
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA")return;const k=e.key.toLowerCase();
  if(k==="r")mark("real");else if(k==="f")mark("false");else if(k==="u")mark("unsure");
  else if(k==="arrowright"){i=Math.min(C.length-1,i+1);render()}else if(k==="arrowleft"){i=Math.max(0,i-1);render()}});
render();
</script></body></html>"""

if __name__ == "__main__":
    main()
