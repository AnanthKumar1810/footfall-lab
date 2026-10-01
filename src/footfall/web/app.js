"use strict";
const $ = id => document.getElementById(id);
let config, sources = [], selectedRun = null, currentDetail = null, drawing = null, points = [], pollTimer;
let reference = null, reviewPoint = null;
async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let data; try { data = await response.json(); } catch { data = {}; }
    throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || response.statusText));
  }
  return response.json();
}
function message(text, error = true) {
  $("message").textContent = text; $("message").classList.toggle("hidden", !text);
  $("message").style.borderColor = error ? "#75683b" : "#416847";
}
function safely(fn) { return (...args) => Promise.resolve(fn(...args)).catch(e => message(e.message)); }
function syncConfig() {
  $("config").value = JSON.stringify(config, null, 2);
  $("directionInfo").textContent = config.lines[0].in_side === 1 ? "IN: positive side" : "IN: negative side";
  drawGeometry();
}
function canvasGeometry(canvas, source, clickPoints = []) {
  const rect = canvas.getBoundingClientRect(), ratio = devicePixelRatio || 1;
  canvas.width = rect.width * ratio; canvas.height = rect.height * ratio;
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio);
  const w = rect.width, h = rect.height;
  const path = pts => { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0]*w,p[1]*h) : ctx.moveTo(p[0]*w,p[1]*h)); };
  for (const zone of source.zones) {
    path(zone.points); ctx.closePath(); ctx.fillStyle = "#86b9e42b"; ctx.fill();
    ctx.strokeStyle = "#9bc9e5"; ctx.lineWidth = 2; ctx.stroke();
  }
  for (const line of source.lines) {
    const a = line.start, b = line.end; path([a,b]); ctx.strokeStyle = "#c1ed9d"; ctx.lineWidth = 3; ctx.stroke();
    for (const p of [a,b]) { ctx.beginPath(); ctx.arc(p[0]*w,p[1]*h,5,0,Math.PI*2); ctx.fillStyle="#c1ed9d";ctx.fill(); }
    const mx=(a[0]+b[0])/2*w,my=(a[1]+b[1])/2*h,dx=(b[0]-a[0])*w,dy=(b[1]-a[1])*h,len=Math.hypot(dx,dy);
    const nx=-dy/len*line.in_side,ny=dx/len*line.in_side;
    ctx.beginPath();ctx.moveTo(mx,my);ctx.lineTo(mx+nx*32,my+ny*32);ctx.stroke();
    ctx.fillStyle="#e4f7d0";ctx.font="12px system-ui";ctx.fillText("IN",mx+nx*45-5,my+ny*45+4);
  }
  if(clickPoints.length){ path(clickPoints);ctx.strokeStyle="#f1c57a";ctx.lineWidth=2;ctx.stroke();
    for(const p of clickPoints){ctx.beginPath();ctx.arc(p[0]*w,p[1]*h,5,0,Math.PI*2);ctx.fillStyle="#f1c57a";ctx.fill();}}
}
function drawGeometry() { if(config) canvasGeometry($("geometry"),config,points); }
async function refreshSources(selectId) {
  sources=await api("/api/sources"); $("source").replaceChildren(new Option("Choose a video",""));
  for(const s of sources) $("source").add(new Option(s.name,s.id));
  const chosen=selectId || sources.find(s=>s.name.startsWith("MOT17"))?.id || sources[0]?.id;
  if(chosen){$("source").value=chosen;await chooseSource();}
}
async function chooseSource(){
  const s=sources.find(s=>s.id===$("source").value); if(!s)return;
  $("preview").src="/api/sources/"+s.id+"/preview";$("preview").hidden=false;$("emptyScene").classList.add("hidden");
  $("sceneStage").style.aspectRatio=s.width+"/"+s.height;$("sceneStage").style.minHeight="0";
  $("sourceInfo").textContent=s.width+" × "+s.height+" · "+s.fps+" FPS · "+s.duration_seconds.toFixed(1)+"s";
  drawing=null;points=[];drawGeometry();
}
async function refreshRuns(){
  const runs=await api("/api/runs");$("runsList").replaceChildren();
  for(const run of runs){
    const button=document.createElement("button");button.className="run-item"+(run.id===selectedRun?" selected":"");
    const title=document.createElement("span");title.textContent=run.summary?.source_name||run.id;
    const subtitle=document.createElement("small");subtitle.textContent=(run.summary?.tracker||run.summary?.mode||"") +" · "+run.status;
    button.append(title,subtitle);button.onclick=safely(()=>loadRun(run.id));$("runsList").append(button);
  }
  return runs;
}
function eventRows(events){
  $("events").replaceChildren();
  if(!events.length){$("events").textContent="No confirmed crossings in this run.";return;}
  for(const e of events){
    const b=document.createElement("button");b.className="event";
    const direction=document.createElement("span");direction.className=e.direction;direction.textContent=(e.direction==="in"?"↘ IN":"↗ OUT");
    const details=document.createElement("span");details.textContent=e.line+" · #"+e.track_id;
    const t=document.createElement("small");t.textContent=e.time_seconds.toFixed(2)+" s";
    b.append(direction,details,t);b.onclick=()=>{$("outputVideo").currentTime=Math.max(0,e.time_seconds-1);$("outputVideo").play().catch(()=>{});};
    $("events").append(b);
  }
}
function plotTimeline(frames){
  const svg=$("timeline");svg.replaceChildren(); if(!frames?.length)return;
  const max=Math.max(1,...frames.map(f=>f.observed_people)), duration=Math.max(1,frames.at(-1).time_seconds);
  const ns="http://www.w3.org/2000/svg", make=(name,attrs)=>{const el=document.createElementNS(ns,name);for(const [k,v]of Object.entries(attrs))el.setAttribute(k,v);svg.append(el);return el;};
  for(let i=0;i<4;i++){let y=10+i*30;make("line",{x1:28,y1:y,x2:790,y2:y,stroke:"#2b3932"});}
  make("polyline",{points:frames.map(f=>(28+f.time_seconds/duration*760)+","+(100-f.observed_people/max*86)).join(" "),fill:"none",stroke:"#c1ed9d","stroke-width":2});
  const first=make("text",{x:28,y:118,fill:"#81998b","font-size":10});first.textContent="0 s";
  const last=make("text",{x:750,y:118,fill:"#81998b","font-size":10});last.textContent=duration.toFixed(1)+" s";
}
async function loadRun(id){
  const changed = selectedRun !== id;
  selectedRun=id; const detail=await api("/api/runs/"+id);currentDetail=detail;
  if(changed && detail.config){
    config=detail.config;syncConfig();
    const source=sources.find(s=>s.name===detail.summary?.source_name);
    if(source){$("source").value=source.id;await chooseSource();}
  }
  $("results").classList.remove("hidden");$("runTitle").textContent=detail.summary?.source_name||id;
  const status=detail.status.status;$("runStatus").textContent=status.toUpperCase();
  const active=["running","queued","encoding"].includes(status);
  $("progress").classList.toggle("hidden",!active);$("cancel").classList.toggle("hidden",!active);$("run").disabled=active;
  $("progress").firstElementChild.style.width=(100*(detail.status.frame||0)/(detail.status.total_frames||1))+"%";
  const counts=detail.summary?.counts||detail.status.snapshot?.counts||{};
  $("inCount").textContent=Object.values(counts).reduce((s,c)=>s+c.in,0);
  $("outCount").textContent=Object.values(counts).reduce((s,c)=>s+c.out,0);
  $("fps").textContent=detail.summary?detail.summary.loop_fps_including_render_and_writes.toFixed(1):"—";
  $("f1").textContent=detail.evaluation?.f1!=null?(100*detail.evaluation.f1).toFixed(1)+"%":"Unmeasured";
  $("evalNote").textContent=detail.evaluation?detail.evaluation.provenance+" · "+detail.evaluation.reference_count+" events":"Requires independent crossing labels";
  if(status==="completed"){
    const base="/api/runs/"+id+"/files/";
    if($("outputVideo").dataset.run!==id){$("outputVideo").src=base+"annotated.mp4";$("outputVideo").dataset.run=id;}
    $("videoDownload").href=base+"annotated.mp4";$("eventsDownload").href=base+"events.csv";$("reportDownload").href=base+"report.html";
    eventRows(detail.events);plotTimeline(detail.timeline);
    $("provenance").textContent=detail.summary.mode+" · "+detail.summary.effect+" · "+detail.summary.frames_processed+" frames";
  }else{
    $("outputVideo").removeAttribute("src");$("outputVideo").dataset.run="";
    $("events").textContent=active?"Processing video. Evidence will appear when the run completes.":detail.status.error||"Run incomplete.";
    $("timeline").replaceChildren();$("provenance").textContent="";
  }
  if(["failed","cancelled","interrupted"].includes(status))message(detail.status.error||status);
  clearTimeout(pollTimer);
  if(active)pollTimer=setTimeout(safely(async()=>{await loadRun(id);await refreshRuns();}),1500);
  await refreshRuns();
}
async function startRun(){
  if(!$("source").value)throw new Error("Choose a video first.");
  config=JSON.parse($("config").value);syncConfig();message("");
  const backend=$("backend").value;
  const result=await api("/api/runs",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
    source_id:$("source").value,config,tracker:$("tracker").value,backend:backend==="onnx"?"onnx":"pytorch",
    device:backend==="cuda"?"0":"cpu",imgsz:Number($("imgsz").value),effect:$("effect").value})});
  await loadRun(result.id);
}
function showStudio(){ $("studio").classList.remove("hidden");$("review").classList.add("hidden");$("navOverview").classList.add("active");$("navReview").classList.remove("active"); }
async function openReview(){
  if(!currentDetail?.summary)throw new Error("Select a completed run first.");
  const source=sources.find(s=>s.name===currentDetail.summary.source_name);
  if(!source)throw new Error("The original video is not available in this workspace.");
  reference=await api("/api/sources/"+source.id+"/reference-template?run="+selectedRun);
  reviewPoint=null;$("reviewConfirmed").checked=false;$("reviewLine").replaceChildren();
  for(const line of currentDetail.config.lines)$("reviewLine").add(new Option(line.name,line.name));
  $("reviewVideo").src="/api/sources/"+source.id+"/video";
  $("studio").classList.add("hidden");$("review").classList.remove("hidden");$("navReview").classList.add("active");$("navOverview").classList.remove("active");renderLabels();
}
function renderLabels(){
  $("labels").replaceChildren();
  for(const [i,event]of reference.events.entries()){
    const row=document.createElement("div");row.className="event";const label=document.createElement("span");
    label.textContent=event.direction.toUpperCase()+" · "+event.line+" · "+event.time_seconds.toFixed(2)+"s";
    const remove=document.createElement("button");remove.className="text-button";remove.textContent="Remove";
    remove.onclick=()=>{reference.events.splice(i,1);renderLabels();};row.append(label,remove);$("labels").append(row);
  }
}
function addLabel(direction){
  if(!reference)return;
  reference.events.push({line:$("reviewLine").value,direction,time_seconds:$("reviewVideo").currentTime,
    point:reviewPoint,note:"Manual source-video review"});reference.events.sort((a,b)=>a.time_seconds-b.time_seconds);renderLabels();
}
function downloadJSON(value,name){
  const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$("source").onchange=safely(chooseSource);$("preview").onload=drawGeometry;
$("upload").onchange=safely(async()=>{
  const file=$("upload").files[0];if(!file)return;
  const data=new FormData();data.append("file",file);message("Uploading video…",false);
  const result=await api("/api/upload",{method:"POST",body:data});await refreshSources(result.id);message("");
});
$("drawLine").onclick=()=>{drawing="line";points=[];$("drawHint").textContent="Click two endpoints on the preview.";};
$("drawZone").onclick=()=>{drawing="zone";points=[];$("drawHint").textContent="Click polygon corners, then click the first point to close (at least three points).";};
$("geometry").onclick=e=>{
  if(!drawing||!$("source").value)return;const r=e.target.getBoundingClientRect();
  const p=[(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height];
  if(drawing==="zone"&&points.length>=3&&Math.hypot(p[0]-points[0][0],p[1]-points[0][1])<.035){
    config.zones=[{name:"waiting",points:[...points],dwell_seconds:10}];points=[];drawing=null;syncConfig();return;
  }
  points.push(p);
  if(drawing==="line"&&points.length===2){config.lines[0].start=points[0];config.lines[0].end=points[1];points=[];drawing=null;syncConfig();}
  drawGeometry();
};
$("flipDirection").onclick=()=>{config.lines[0].in_side*=-1;syncConfig();};
$("clearZone").onclick=()=>{config.zones=[];syncConfig();};
$("applyConfig").onclick=safely(()=>{const c=JSON.parse($("config").value);if(!c.lines?.length||!Array.isArray(c.zones))throw new Error("Configuration needs lines and zones arrays.");config=c;syncConfig();});
$("run").onclick=safely(startRun);
$("cancel").onclick=safely(async()=>{await api("/api/runs/"+selectedRun+"/cancel",{method:"POST"});message("Cancellation requested.",false);});
$("openReview").onclick=safely(openReview);$("navReview").onclick=safely(openReview);
$("backStudio").onclick=showStudio;$("navOverview").onclick=showStudio;
$("reviewVideo").onloadedmetadata=()=>canvasGeometry($("reviewCanvas"),currentDetail.config);
$("reviewVideo").onclick=e=>{
  const r=e.target.getBoundingClientRect();if(e.clientY>r.bottom-42)return;e.target.pause();
  reviewPoint=[(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height];
  $("reviewPosition").textContent="Selected point: "+reviewPoint.map(v=>v.toFixed(3)).join(", ");
};
$("addIn").onclick=()=>addLabel("in");$("addOut").onclick=()=>addLabel("out");
$("saveLabels").onclick=safely(()=>{if(!$("reviewConfirmed").checked)throw new Error("Confirm that you reviewed the full clip before exporting ground truth.");downloadJSON(reference,selectedRun+"-reference.json");});
$("score").onclick=safely(async()=>{
  if(!$("reviewConfirmed").checked)throw new Error("Complete and confirm an independent full-clip review first.");
  await api("/api/runs/"+selectedRun+"/evaluate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({reference,tolerance:.75})});
  showStudio();await loadRun(selectedRun);message("Evaluation saved with annotation provenance.",false);
});
window.addEventListener("resize",()=>{drawGeometry();if(currentDetail?.config&&!$("review").classList.contains("hidden"))canvasGeometry($("reviewCanvas"),currentDetail.config);});
(async()=>{config=await api("/api/config");syncConfig();await refreshSources();const runs=await refreshRuns();if(runs.length)await loadRun(runs[0].id);})().catch(e=>message(e.message));
