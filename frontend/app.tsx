import React, { useEffect, useRef, useState } from "react"
import { createRoot } from "react-dom/client"
import { AudioLines, Upload, Mic, ShieldCheck, Clock3, ArrowRight, ArrowUpRight,
  FileAudio2, X, LoaderCircle, Square, Download, Play, SlidersHorizontal,
  ChevronDown, Printer, AlertCircle, Monitor } from "lucide-react"
import "@fontsource-variable/manrope/index.css"
import mark from "./vaani.svg"
import "./style.css"
import { analyzeDemo, type Result, type Progress } from "./chunks"

type Info = {device: string; epoch: number; public_demo: boolean; precision?:string; max_seconds:number; max_recording_seconds?:number}
const time = (n: number) => Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2,"0")
const pct = (n: number) => (n * 100).toFixed(1) + "%"
const formats = ".wav,.mp3,.flac,.m4a,.ogg,.webm,.aac,.mp4"

async function demoAudio(file:File, limit:number, autoStopped:boolean) {
  const context = new OfflineAudioContext(1, 1, 16000)
  const decoded = await context.decodeAudioData(await file.arrayBuffer())
  if (decoded.duration < 4 || (decoded.duration > limit && !autoStopped))
    throw new RangeError("Choose a clip between 4 and "+limit+" seconds for the demo.")
  // The final MediaRecorder packet can extend past the automatic stop time.
  const renderer = new OfflineAudioContext(1, Math.min(decoded.length,limit*16000), 16000)
  const source = renderer.createBufferSource()
  source.buffer = decoded
  source.connect(renderer.destination)
  source.start()
  const samples = (await renderer.startRendering()).getChannelData(0)
  const bytes = new ArrayBuffer(samples.length * 2)
  const view = new DataView(bytes)
  for (let i=0;i<samples.length;i++)
    view.setInt16(i*2, Math.max(-32768, Math.min(32767, Math.round(samples[i]*32768))), true)
  return bytes
}

function Guide({more,demo}:{more:()=>void;demo:boolean}) {
  return <aside>
    <div className="guide">
      <div className="eyebrow"><AudioLines size={18}/> Analysis guide</div>
      <h2>How it works</h2>
      <p>The model checks four seconds of speech at a time, moving forward two seconds with each step.</p>
      <svg className="diagram" viewBox="0 0 308 116" role="img" aria-label="Two overlapping four-second windows covering six seconds of audio">
        <rect x="5" y="9" width="199" height="69" rx="9" fill="#5bd9bc" fillOpacity=".10" stroke="#79e7c6"/>
        <rect x="104" y="20" width="199" height="69" rx="9" fill="#b6b7ff" fillOpacity=".09" stroke="#c0bcff" strokeDasharray="4 3"/>
        {Array.from({length:73},(_,i)=>{
          const g = (x:number,s:number)=>Math.exp(-(((i-x)/s)**2))
          const h = 3+(g(12,6)*39+g(26,4)*20+g(38,5)*41+g(54,7)*25+g(64,3)*34)*(.42+.58*Math.sin(i*5.1)**2)
          return <rect key={i} x={10+i*4} y={49-h/2} height={h} width="2.4" rx="1.2" fill={i<24?"#80e6c9":i<49?"#ebfffa":"#cac6ff"}/>
        })}
        {[0,2,4,6].map((n,i)=><text key={i} x={6+99*i} y="110" textAnchor={i===0?"start":i===3?"end":"middle"} fill="#d3e5e6" fontSize="11">{n}s</text>)}
      </svg>
      <p>You'll see which windows crossed your threshold and can play them back.</p>
      <button className="link" onClick={more}>Understand the results <ArrowUpRight size={16}/></button>
    </div>
    <div className="privacy"><ShieldCheck size={23}/><div><strong>{demo?"Before you share":"Private by design"}</strong>
      <p>{demo?"Audio travels through the hosting provider to the demo server for analysis. Vaani keeps no recording history. Avoid personal details and children’s voices.":"Audio is processed on this computer. The app keeps no recording history."}</p></div></div>
  </aside>
}

function Waveform({file}:{file:File}) {
  const [bars,setBars]=useState<number[]>([])
  useEffect(()=>{
    let active=true
    async function draw(){
      const context=new OfflineAudioContext(1,1,16000)
      const buffer=await context.decodeAudioData(await file.arrayBuffer())
      if(!active || buffer.duration>301)return
      const samples=buffer.getChannelData(0)
      const width=Math.ceil(samples.length/120)
      const peaks=Array.from({length:120},(_,i)=>{
        let peak=0
        for(let j=i*width;j<(i+1)*width && j<samples.length;j+=4)
          peak=Math.max(peak,Math.abs(samples[j]))
        return peak
      })
      const high=Math.max(...peaks,0.001)
      setBars(peaks.map(p=>Math.max(2,44*p/high)))
    }
    // Native audio playback and server decoding also support files Web Audio cannot decode.
    if(file.size<=12*1024*1024)draw().catch(()=>setBars([]))
    return ()=>{active=false}
  },[file])
  return bars.length?<svg width="100%" height="48" viewBox="0 0 480 48" preserveAspectRatio="none"
      aria-label="Audio waveform" role="img">
    {bars.map((h,i)=><rect key={i} x={4*i} y={24-h/2} width="2.8" height={h} rx="1.4" fill="#25998a"/>)}
  </svg>:null
}

function Summary({data,seek}:{data:Result;seek:(s:number)=>void}) {
  const [selected,setSelected] = useState(0)
  const score = data.window_scores[selected]
  function download() {
    const rows = data.window_scores.map(w=>[w.start_sec,w.end_sec,w.sld_prob,data.threshold,w.prediction].join(","))
    const link = document.createElement("a")
    link.href = URL.createObjectURL(new Blob([["start_sec,end_sec,score,threshold,result", ...rows].join("\n")], {type:"text/csv"}))
    link.download="vaani-windows.csv"
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  }
  return <section className="card summary" aria-live="polite">
    <div className="row"><h2><span className="print-name">Vaani · </span>Analysis results</h2><div className="row">
      <button className="outline" onClick={download}><Download/> CSV</button>
      <button className="outline" onClick={()=>window.print()}><Printer/> Print report</button></div></div>
    <div className="metrics">
      <div>Flagged windows<b>{data.n_windows_positive} of {data.n_windows_total}</b></div>
      <div>Flagged share<b>{pct(data.positive_rate)}</b></div>
      <div>Mean score<b>{data.mean_window_score.toFixed(3)}</b></div>
      <div>Threshold<b>{data.threshold.toFixed(2)}</b></div>
    </div>
    <div className="row"><strong>Window timeline</strong><small>{time(data.duration_sec)} audio · Analyzed in {data.processing_time_sec}s</small></div>
    <p>Select a bar to play its four seconds. Amber marks scores at or above the threshold.</p>
    <div className="timeline">
      {data.window_scores.map((w,i)=><button key={w.start_sec}
        aria-pressed={i===selected} className={w.prediction==="SLD"?"flag":""}
        onClick={()=>{setSelected(i);seek(w.start_sec)}} title={time(w.start_sec)+" · "+pct(w.sld_prob)}
        aria-label={"Play window at "+w.start_sec+" seconds, score "+w.sld_prob.toFixed(3)}>
        <span style={{height:Math.max(4,100*w.sld_prob)+"%"}}/></button>)}
    </div>
    <div className="row detail"><span>{time(score.start_sec)} – {time(score.end_sec)} · Score {score.sld_prob.toFixed(3)}</span>
      <button className="text" onClick={()=>seek(score.start_sec)}><Play/> Play window</button></div>
    <p>Only complete, audible windows are scored. Windows overlap, so the flagged share measures neither time spent stuttering nor the percentage of syllables affected.</p>
  </section>
}
function App() {
  const [info,setInfo]=useState<Info|null>(null)
  const [consent,setConsent]=useState(false)
  const demo = info?.public_demo ?? !["127.0.0.1","localhost","[::1]"].includes(location.hostname)
  const secondsLimit = info?.max_recording_seconds ?? info?.max_seconds ?? (demo?60:300)
  const fileLimit = demo?16:50
  const [offline,setOffline]=useState(false)
  const [recordMode,setRecordMode]=useState(false)
  const [seconds,setSeconds]=useState(0)
  const [recording,setRecording]=useState(false)
  const [requesting,setRequesting]=useState(false)
  const [drag,setDrag]=useState(false)
  const [threshold,setThreshold]=useState(.5)
  const [file,setFile]=useState<File|null>(null)
  const [source,setSource]=useState("")
  const [error,setError]=useState("")
  const [busy,setBusy]=useState(false)
  const [progress,setProgress]=useState<Progress|null>(null)
  const controller=useRef<AbortController|null>(null)
  const autoStopped=useRef(false)
  const [data,setData]=useState<Result|null>(null)
  const [page,setPage]=useState("")
  const mic=useRef<MediaRecorder|null>(null)
  const audio=useRef<HTMLAudioElement>(null)
  const input=useRef<HTMLInputElement>(null)
  const dialog=useRef<HTMLDialogElement>(null)
  const stopAt=useRef<number|null>(null)
  function more(title:string) {setPage(title);dialog.current?.showModal()}
  useEffect(()=>{
    async function check() {
      try {
        const r=await fetch("/model/info")
        if (!r.ok) throw Error()
        setInfo(await r.json());setOffline(false)
      } catch {setOffline(true)}
    }
    check()
    const id=setInterval(check,15000)
    return ()=>clearInterval(id)
  },[])
  useEffect(()=>{
    if(!file){setSource("");return}
    const url=URL.createObjectURL(file)
    setSource(url)
    return ()=>URL.revokeObjectURL(url)
  },[file])
  function choose(f?:File, stoppedAtLimit=false) {
    autoStopped.current=stoppedAtLimit
    setError("");setData(null);setFile(null);setConsent(false);stopAt.current=null
    if(!f)return
    if(f.size>fileLimit*1024*1024)return setError("Choose a file up to "+fileLimit+" MiB.")
    if(!f.size)return setError("This file is empty.")
    if(!formats.split(",").some(ext=>f.name.toLowerCase().endsWith(ext)))
      return setError("Choose a supported audio file. WAV works best.")
    setFile(f)
  }
  async function record(){
    if(recording){mic.current?.stop();return}
    setRequesting(true);setError("")
    let stream:MediaStream|undefined
    try {
      stream=await navigator.mediaDevices.getUserMedia({audio:true})
      const recorder=new MediaRecorder(stream)
      mic.current=recorder
      const chunks:Blob[]=[]
      recorder.ondataavailable=e=>chunks.push(e.data)
      const start=Date.now()
      let stoppedAtLimit=false
      recorder.start()
      const timer=setInterval(()=>{
        const now=Math.floor((Date.now()-start)/1000)
        setSeconds(now)
        if(now>=(demo?secondsLimit:secondsLimit-1) && recorder.state==="recording"){
          stoppedAtLimit=true
          recorder.stop()
        }
      },200)
      recorder.onstop=()=>{
        clearInterval(timer)
        stream?.getTracks().forEach(t=>t.stop())
        setRecording(false)
        const ext=recorder.mimeType.includes("mp4")?"m4a":recorder.mimeType.includes("ogg")?"ogg":"webm"
        choose(new File(chunks,"Recording."+ext,{type:recorder.mimeType}),stoppedAtLimit)
      }
      setSeconds(0);setRecording(true)
    } catch {
      stream?.getTracks().forEach(t=>t.stop())
      setError("Microphone unavailable. Allow access in your browser or upload a file.")
    } finally {setRequesting(false)}
  }
  async function analyze(){
    if(!file||busy||!info||(demo&&!consent))return
    setBusy(true);setData(null);setError("")
    const task=new AbortController()
    controller.current=task
    try{
      if(demo){
        let pcm:ArrayBuffer
        try{pcm=await demoAudio(file,secondsLimit,autoStopped.current)}
        catch(e){setError(e instanceof RangeError?e.message:"This browser could not decode the clip. Try WAV.");return}
        setData(await analyzeDemo(pcm,info.max_seconds,threshold,task.signal,setProgress))
      } else {
        const form=new FormData()
        form.append("file",file)
        const r=await fetch("/predict?threshold="+threshold,{method:"POST",body:form})
        const body=await r.json()
        if(!r.ok){setError(typeof body.detail==="string"?body.detail:"Could not analyze this recording.");return}
        setData(body)
      }
      requestAnimationFrame(()=>document.querySelector(".summary")?.scrollIntoView({behavior:"smooth",block:"nearest"}))
    } catch(e){
      if(!task.signal.aborted)setError(e instanceof Error && e.constructor===Error?e.message:"Could not reach Vaani. Please try again shortly.")
    } finally{controller.current=null;setProgress(null);setBusy(false)}
  }
  function seek(start:number) {
    const player=audio.current
    if(!player)return
    stopAt.current=start+4
    player.currentTime=start
    player.play().catch(()=>setError("Your browser cannot play this audio format. Try a WAV file."))
  }
  return <>
    <header><div className="wrap top">
      <div className="brand"><img src={mark} width="40" height="40" alt=""/>Vaani</div>
      <nav><a href="#analysis" aria-current="page">Analyze</a>
      <button onClick={()=>more("Research")}>Research</button>
      <button onClick={()=>more("About")}>About</button></nav>
      <div className={"status"+(info&&!offline?" on":"")}><i/>{offline?"Offline":info?"Model ready":"Connecting"}</div>
    </div></header>
    <main className="wrap" id="analysis">
      <div className="intro"><h1>Speech analysis</h1>
        <p>Explore patterns of stuttering-like disfluency in a speech recording.</p></div>
      <div className="layout">
        <section className="card workspace">
          <div className="tabs">
            <button disabled={recording||requesting||busy} aria-pressed={!recordMode} onClick={()=>{if(recordMode){choose();setRecordMode(false)}}}><Upload/> Upload file</button>
            <button disabled={busy} aria-pressed={recordMode} onClick={()=>{if(!recordMode){choose();setRecordMode(true)}}}><Mic/> Record audio</button>
          </div>
          {!file && !recordMode && <>
            <input ref={input} hidden type="file" accept={formats} onChange={e=>{choose(e.target.files?.[0]);e.target.value=""}}/>
            <button className={"drop"+(drag?" drag":"")} onClick={()=>input.current?.click()}
              onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)}
              onDrop={e=>{e.preventDefault();setDrag(false);choose(e.dataTransfer.files[0])}}>
              <span className="icon"><FileAudio2 size={32}/></span>
              <strong>{drag?"Release to add audio":"Drop your audio file here"}</strong>
              <span>or <u>browse files</u> on your device</span>
              <small>WAV, MP3, M4A, FLAC, OGG, WebM and more</small>
            </button>
          </>}
          {!file && recordMode && <div className="drop">
            <strong>{recording?time(seconds):"Record a speech sample"}</strong>
            <span>{recording?"Recording from microphone":"Use a quiet space and speak naturally."}</span>
            <button disabled={requesting||(!recording&&!info)} className="outline" onClick={record}>{recording?<Square/>:<Mic/>}{recording?"Stop recording":requesting?"Connecting…":"Start recording"}</button>
          </div>}
          {file && <div className="drop preview">
            <div className="row"><FileAudio2/><strong>{file.name}</strong>
            <button aria-label="Remove recording" disabled={busy} onClick={()=>choose()}><X/></button></div>
            <Waveform file={file}/>
            <audio ref={audio} src={source} controls onTimeUpdate={e=>{
              if(stopAt.current!==null && e.currentTarget.currentTime>=stopAt.current){
                e.currentTarget.pause();stopAt.current=null
              }
            }} onPause={()=>{stopAt.current=null}}/>
            <small>{(file.size/1024/1024).toFixed(2)} MiB</small>
          </div>}
          <div className="row limits"><span><Clock3/> 4 sec – {secondsLimit%60===0?secondsLimit/60+" min":secondsLimit+" sec"}</span><span>Up to {fileLimit} MiB</span></div>
          {demo && secondsLimit===60 && !busy && <p className="estimate">A one-minute recording takes about five minutes to analyze. Keep this tab open.</p>}
          <details>
            <summary><SlidersHorizontal/> Detection threshold <b>{threshold.toFixed(2)}</b><ChevronDown/></summary>
            <input aria-label="Detection threshold" type="range" min=".1" max=".9" step=".05" value={threshold} disabled={busy}
              onChange={e=>{setThreshold(+e.target.value);setData(null)}}/>
            <p>Lower values flag more windows. The research default is 0.50.</p>
          </details>
          {error && <div className="error" role="alert"><AlertCircle/>{error}</div>}
          {demo && file && <label className="consent">
            <input type="checkbox" disabled={busy} checked={consent} onChange={e=>setConsent(e.target.checked)}/>
            I have permission to send this adult voice sample through the hosting provider to Vaani’s server for analysis.
          </label>}
          {progress && <div className="progress" role="status">
            <div className="row"><strong>{Math.floor(100*progress.done/progress.total)}% complete</strong>
              <button className="text" onClick={()=>controller.current?.abort()}>Cancel</button></div>
            <progress aria-label="Analysis progress" value={progress.done} max={progress.total}/>
            <small>{progress.waiting?"Server busy. Retrying automatically…":"About "+time(progress.remaining)+" remaining"} · Keep this tab open</small>
          </div>}
          <button className="primary" disabled={busy||!file||!info||offline||(demo&&!consent)} onClick={analyze}>
            {busy?<><LoaderCircle className="spin"/> Analyzing speech…</>:<>Analyze speech <ArrowRight/></>}
          </button>
          {offline&&<p role="alert">Vaani is offline. Reconnecting automatically.</p>}
        </section>
        <Guide demo={demo} more={()=>more("Understanding results")}/>
      </div>
      {data && <Summary data={data} seek={seek}/>}
      <footer><span><Monitor/> {demo?"Public research demo":"Local research tool"} {info?" · "+(info.device==="cuda"?"GPU":"CPU"):""}{info?.precision==="int8"?" · INT8":""}</span>
        <span>For research use only. Results cannot diagnose a speech disorder.</span></footer>
    </main>
    <dialog ref={dialog} aria-label={page}>
      <div className="row"><h2>{page}</h2><button aria-label="Close" onClick={()=>dialog.current?.close()}><X/></button></div>
      {page==="About"?<>
        <p>Vaani explores how acoustic patterns and linguistic context relate to disfluency.</p>
        <p>Vaani uses a trained WavLM-Large model with fixed linguistic inputs. It does not transcribe speech or save recordings.</p>
        {!demo && <a className="text" href="/docs" target="_blank" rel="noreferrer">Local API documentation <ArrowUpRight/></a>}
      </>:page==="Research"?<>
        <p>Training starts with SEP-28k speech clips. The second stage uses time-aligned annotations from 23 UCLASS recordings by 20 speakers, including adults.</p>
        <p>The original full-precision model was evaluated on 638 windows from four held-out speakers. At a threshold of 0.50, neutral linguistic inputs yielded F1 0.939 and specificity 40.8%. The model flagged 42 of 71 negative windows.</p>
        {info?.precision==="int8"&&<p>This demo uses an experimental quantized copy. Individual scores and flags can differ from the original.</p>}
        <p>Most validation windows contained disfluencies. Results on this small sample may not generalize to other speakers, children or recording conditions.</p>
      </>:<>
        <p>Each score represents how strongly the model associates one four-second window with stuttering-like disfluency. It cannot identify the exact moment of an event.</p>
        <p>The flagged share is the number of windows at or above your threshold divided by the number analyzed. Overlapping windows can flag the same event twice. Quiet windows and partial windows at the end are skipped.</p>
        <p>Use the timeline to listen to the original speech. These scores cannot determine clinical severity.</p>
      </>}
    </dialog>
  </>
}
createRoot(document.getElementById("root")!).render(<App/>)
