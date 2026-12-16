"""Create a self-contained HTML report from a complete reusable experiment."""
import json,argparse
from pathlib import Path

TEMPLATE='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RL Sandbox experiment</title><style>
*{box-sizing:border-box}body{background:#111820;color:#e4edf4;font:15px system-ui,sans-serif;margin:0}main{max-width:1040px;margin:auto;padding:30px 20px}h1{font-size:34px;margin:4px 0}h2{font-size:18px}h3{font-size:15px}p{color:#abc0d0}section{background:#1b2732;border:1px solid #314454;border-radius:12px;padding:20px;margin:15px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;border-bottom:1px solid #344857;padding:11px 5px}th{color:#a9bdcc}pre{font:22px/1.45 monospace;letter-spacing:3px;background:#101820;padding:18px;border-radius:8px;overflow:auto;color:#9fe6d2}button,select{background:#304958;border:1px solid #4e6878;color:white;padding:8px;border-radius:7px}input{accent-color:#5dd9ba;width:100%}svg{width:100%;height:auto}small{color:#adc3d0}strong{color:#79e2c3}@media(max-width:740px){.grid{grid-template-columns:1fr}}
</style></head><body><main><small>RL SANDBOX / EXPERIMENT REPORT</small><h1 id="title"></h1><p id="summary"></p><div class="grid"><section><h2>Validation performance</h2><svg id="plot" viewBox="0 0 520 255" xmlns="http://www.w3.org/2000/svg"></svg><p id="best"></p></section><section><h2>Policy replay</h2><select id="split"></select> <select id="replay"></select><pre id="frame"></pre><input id="slider" type="range" min="0" value="0"><button id="play">Play</button> <span id="step"></span><p id="outcome"></p></section></div><section><h2>Final evaluation</h2><div style="overflow:auto"><table id="results"></table></div><p id="gate"></p><p id="paired"></p></section><p id="hash"></p></main><script>
const data=/*DATA*/,p=data.progress,r=data.final,$=id=>document.getElementById(id);
const pct=x=>(x*100).toFixed(1)+"%";
$("title").textContent=r.task==="orbital"?"Orbital Catch":r.task==="beacon-memory"?"Beacon Run · visit memory":"Beacon Run";$("summary").textContent=p.episode+" training episodes · "+p.steps.toLocaleString()+" interactions · benchmark "+r.benchmark.version;
$("best").textContent="Selected validation checkpoint: "+pct(p.best.win_rate)+" at episode "+p.best.episode+(p.best.hard_win_rate===undefined?"":" · hard validation "+pct(p.best.hard_win_rate));
let svg=$("plot"),ns="http://www.w3.org/2000/svg",L=54,T=20,R=500,B=200;function el(name,attrs,text){let e=document.createElementNS(ns,name);for(let [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text)e.textContent=text;svg.appendChild(e);return e}for(let i=0;i<=4;i++){let y=B-(B-T)*i/4;el("line",{x1:L,x2:R,y1:y,y2:y,stroke:"#3a4d5b"});el("text",{x:L-7,y:y+5,fill:"#aac1ce","text-anchor":"end","font-size":13},i*25+"%")}let xs=e=>L+(R-L)*e/p.episode,ys=w=>B-(B-T)*w;el("polyline",{points:p.history.map(h=>xs(h.episode)+","+ys(h.win_rate)).join(" "),fill:"none",stroke:"#5dd9ba","stroke-width":3});if(p.history[0].hard_win_rate!==undefined){el("polyline",{points:p.history.map(h=>xs(h.episode)+","+ys(h.hard_win_rate)).join(" "),fill:"none",stroke:"#e3ae68","stroke-width":3});el("text",{x:350,y:14,fill:"#e3ae68","font-size":12},"Hard validation")}for(let h of p.history)el("circle",{cx:xs(h.episode),cy:ys(h.win_rate),r:3,fill:"#5dd9ba"});el("text",{x:L,y:225,fill:"#aac1ce","font-size":13},"0");el("text",{x:R,y:225,fill:"#aac1ce","font-size":13,"text-anchor":"end"},p.episode+" episodes");
let rows="<tr><th>Split</th><th>Policy</th><th>Wins</th><th>Win rate</th><th>Mean reward</th></tr>";for(let [split,entry] of Object.entries(r.splits))for(let [name,m] of Object.entries(entry.results))rows+="<tr><td>"+split+"</td><td>"+name+"</td><td>"+m.wins+" / "+m.episodes+"</td><td>"+pct(m.win_rate)+"</td><td>"+m.mean_return.toFixed(3)+"</td></tr>";$("results").innerHTML=rows;
$("gate").textContent="Promotion: "+(r.promotion.accepted?"accepted":"rejected")+" against "+r.promotion.against;let v=r.splits.test.comparison;$("paired").textContent="Paired win-rate change: "+pct(v.delta_win_rate)+" (95% map-bootstrap interval "+v.paired_bootstrap_ci95.map(pct).join(" to ")+")";$("hash").textContent="Benchmark SHA-256: "+r.benchmark_hash;
let timer=null,replay;function stop(){clearInterval(timer);timer=null;$("play").textContent="Play"}function draw(){let i=+$("slider").value;$("frame").textContent=replay.frames[i];$("step").textContent=i+" / "+(replay.frames.length-1);$("outcome").textContent="Seed "+replay.seed+" · "+replay.outcome+" · return "+replay.return.toFixed(3)}function select(){stop();replay=r.splits[$("split").value].results.trained.replays[+$("replay").value];$("slider").max=replay.frames.length-1;$("slider").value=0;draw()}function split(){let rs=r.splits[$("split").value].results.trained.replays;$("replay").innerHTML=rs.map((x,i)=>"<option value="+i+">Map "+(i+1)+" · "+x.outcome+"</option>").join("");select()}$("split").innerHTML=Object.keys(r.splits).map(s=>"<option>"+s+"</option>").join("");$("split").onchange=split;$("replay").onchange=select;$("slider").oninput=()=>{stop();draw()};$("play").onclick=()=>{if(timer){stop();return}if(+$("slider").value>=+$("slider").max)$("slider").value=0;$("play").textContent="Pause";timer=setInterval(()=>{if(+$("slider").value>=+$("slider").max){stop();return}$("slider").value=+$("slider").value+1;draw()},160)};split();
</script></body></html>'''

def make_report(directory,output=None):
    directory=Path(directory)
    progress=json.loads((directory/"progress.json").read_text())
    final=json.loads((directory/"final.json").read_text())
    # The dashboard needs summaries and sampled replays, but not thousands of episode rows.
    for entry in final["splits"].values():
        for result in entry["results"].values(): result.pop("per_episode",None)
    progress.pop("sampler_rng",None);progress.pop("benchmark",None)
    final["benchmark"]={"version":final["benchmark"]["version"]}
    data={"progress":progress,"final":final}
    path=Path(output) if output else directory/"dashboard.html"
    # Escape closing tags in JSON embedded in a script.
    path.write_text(TEMPLATE.replace("/*DATA*/",json.dumps(data,separators=(",",":")).replace("</","<\\/")),encoding="utf-8")
    return path

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory");p.add_argument("--output");a=p.parse_args();print(make_report(a.directory,a.output))
