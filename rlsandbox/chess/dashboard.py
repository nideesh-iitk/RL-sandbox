"""Offline chess evaluation dashboard with legal recorded game playback."""
import json,argparse
from pathlib import Path
from .rules import Position,Game

HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Chess RL evaluation</title><style>
*{box-sizing:border-box}body{background:#111923;color:#e6edf4;font:15px system-ui,sans-serif;margin:0}main{max-width:1050px;margin:auto;padding:28px 20px}h1{font-size:34px;margin:8px 0}h2{font-size:18px}p,small{color:#aec0d1}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}section{background:#1d2a37;border:1px solid #30465a;border-radius:12px;padding:20px;margin:12px 0}table{border-collapse:collapse;width:100%}th,td{padding:8px 6px;text-align:left;border-bottom:1px solid #385062;font-size:13px}th{color:#9fb9ca}button,select{padding:9px;background:#32495d;border:1px solid #48677e;border-radius:6px;color:white}#board{display:grid;grid-template-columns:repeat(8,1fr);aspect-ratio:1;width:min(100%,400px);margin:12px auto;border:1px solid #789}#board div{display:grid;place-items:center;font-size:clamp(24px,5vw,42px);font-family:"DejaVu Sans",serif;color:#182533}#board .light{background:#e0d9bf}#board .dark{background:#91aa96}input{width:100%;accent-color:#6ed2bb}.controls{display:flex;gap:8px;flex-wrap:wrap}svg{width:100%}@media(max-width:760px){.grid{grid-template-columns:1fr}} 
</style><main><small>RL SANDBOX / CHESS</small><h1 id="title"></h1><p id="detail"></p><div class="grid"><section><h2>Recorded game</h2><div class="controls"><select id="group"></select><select id="game"></select></div><div id="board"></div><input id="frame" type="range" min="0" value="0"><div class="controls"><button id="play">Play</button><span id="step"></span></div><p id="result"></p></section><section><h2>Independent test results</h2><div style="overflow:auto"><table id="table"></table></div><p>Games ending at the experiment cap are recorded as draws or timeouts, never material-adjudicated wins. No Elo is inferred.</p><h2>Validation progress</h2><svg id="plot" viewBox="0 0 440 220"></svg><p id="selection"></p></section></div></main><script>
const data=/*DATA*/,$=x=>document.getElementById(x),pct=x=>(x*100).toFixed(1)+"%";
$("title").textContent=data.task;$("detail").textContent=data.description;
let rows="<tr><th>Match</th><th>Wins</th><th>Win rate</th><th>Other results</th></tr>";for(let [name,x] of Object.entries(data.groups))rows+="<tr><td>"+name+"</td><td>"+x.wins+" / "+x.games+"</td><td>"+pct(x.wins/x.games)+"</td><td>"+x.other+"</td></tr>";$("table").innerHTML=rows;
let svg=$("plot"),ns="http://www.w3.org/2000/svg";function el(tag,attrs,t){let e=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(t)e.textContent=t;svg.appendChild(e)}
if(data.history.length){let max=Math.max(1,...data.history.map(p=>p.x));for(let i=0;i<=4;i++){let y=180-i*42;el("line",{x1:48,x2:425,y1:y,y2:y,stroke:"#486072"});el("text",{x:42,y:y+4,fill:"#aac1cd","font-size":12,"text-anchor":"end"},i*25+"%")}let xs=e=>48+e/max*377,ys=v=>180-v*168;el("polyline",{points:data.history.map(r=>xs(r.x)+","+ys(r.win_rate)).join(" "),fill:"none",stroke:"#6ed2bb","stroke-width":3});for(let p of data.history)el("circle",{cx:xs(p.x),cy:ys(p.win_rate),r:3,fill:"#6ed2bb"});$("selection").textContent="Selected checkpoint: "+pct(Math.max(...data.history.map(p=>p.win_rate)))+" validation wins."}else $("selection").textContent="Fixed training budget; no checkpoint selection was performed.";
const symbols={K:"♔",Q:"♕",R:"♖",B:"♗",N:"♘",P:"♙",k:"♚",q:"♛",r:"♜",b:"♝",n:"♞",p:"♟"};
let timer=null,game;function stop(){clearInterval(timer);timer=null;$("play").textContent="Play"}function draw(){let i=+$("frame").value,fen=game.frames[i],cells=[];for(let ch of fen.split(" ")[0]){if(ch=="/")continue;if(/[1-8]/.test(ch))cells.push(...Array(+ch).fill(""));else cells.push(symbols[ch])}$("board").replaceChildren(...cells.map((c,n)=>{let d=document.createElement("div");d.className=(Math.floor(n/8)+n%8)%2?"dark":"light";d.textContent=c;return d}));$("step").textContent=i+" / "+(game.frames.length-1)+(i?" · "+game.moves[i-1]:" · start");$("result").textContent="Seed "+game.seed+" · "+game.outcome}
function select(){stop();game=data.groups[$("group").value].replays[+$("game").value];$("frame").max=game.frames.length-1;$("frame").value=0;draw()}function group(){let games=data.groups[$("group").value].replays;$("game").innerHTML=games.map((x,i)=>"<option value="+i+">Game "+(i+1)+" · "+x.outcome+"</option>").join("");select()}$("group").innerHTML=Object.keys(data.groups).filter(k=>data.groups[k].replays.length).map(k=>"<option>"+k+"</option>").join("");$("group").onchange=group;$("game").onchange=select;$("frame").oninput=()=>{stop();draw()};$("play").onclick=()=>{if(timer){stop();return}if(+$("frame").value>=+$("frame").max)$("frame").value=0;$("play").textContent="Pause";timer=setInterval(()=>{if(+$("frame").value>=+$("frame").max){stop();return}$("frame").value=+$("frame").value+1;draw()},250)};group();
</script>'''

def replay(game):
    p=Position.from_fen(game["fen"]);frames=[p.fen()]
    for move in game["moves"]:
        p=p.play(move);frames.append(p.fen())
    return {"seed":game["seed"],"outcome":game["outcome"],"frames":frames,"moves":game["moves"]}

def build(source,output):
    r=json.loads(Path(source).read_text())
    history=[{"x":h.get("episode",h.get("generation",0)),"win_rate":h["win_rate"]} for h in r.get("history",[])]
    groups={}
    if r["task"]=="chess-full":
        for k,v in r["evaluation"].items():
            groups[k]={"games":v["games"],"wins":v["wins"],"other":f'{v["draws"]} draws / {v["losses"]} losses',"replays":[replay(g) for g in v["records"][:4]]}
        description=f'{r["games"]} self-play training games · {r["plies"]} training plies'
    else:
        for split,entries in r["final"].items():
            for k,v in entries.items():groups[split+" / "+k]={"games":v["games"],"wins":v["wins"],"other":f'{v["draws"]} draws / {v["timeouts"]} timeouts',"replays":[replay(g) for g in v["games_data"] if "fen" in g]}
        description="KQK endgame curriculum · fresh seeded test positions"
    if not groups:raise ValueError("Finalize evaluation before generating report")
    data={"task":r["task"],"description":description,"history":history,"groups":groups}
    Path(output).write_text(HTML.replace("/*DATA*/",json.dumps(data,separators=(",",":")).replace("</","<\\/")),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source");p.add_argument("output");a=p.parse_args();build(a.source,a.output)
