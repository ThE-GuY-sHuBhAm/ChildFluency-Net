import React, { useEffect, useRef, useState } from "react"
import { createRoot } from "react-dom/client"
import { AudioLines, Upload, Mic, ShieldCheck, Clock3, ArrowRight, ArrowUpRight,
  FileAudio2, X, LoaderCircle, Square, SlidersHorizontal,
  ChevronDown, AlertCircle, Monitor } from "lucide-react"
import "@fontsource-variable/manrope/index.css"
import { Results } from "./Results"
import { time } from "./overview"
import mark from "./vaani.svg"
import "./style.css"
import { analyzeDemo, type Result, type Progress } from "./chunks"

type Info = {device: string; epoch?: number; detector?:string; high?:number; public_demo: boolean; precision?:string; max_seconds:number; max_recording_seconds?:number; gemini_reports?:boolean}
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
      <div className="eyebrow"><AudioLines size={18}/> Listening guide</div>
      <h2>Four seconds at a time</h2>
      <p>Vaani divides your recording into clips. Select a clip to hear it, or replay adjacent highlights together.</p>
      <svg className="diagram" viewBox="0 0 308 116" role="img" aria-label="Three consecutive four-second clips covering twelve seconds of audio">
        {[0,1,2].map(i=><rect key={i} x={6+99*i} y="13" width="96" height="72" rx="9" fill="#5bd9bc" fillOpacity=".10" stroke={i===1?"#ffbf6b":"#79e7c6"}/>)}
        {Array.from({length:73},(_,i)=>{
          const g = (x:number,s:number)=>Math.exp(-(((i-x)/s)**2))
          const h = 3+(g(12,6)*39+g(26,4)*20+g(38,5)*41+g(54,7)*25+g(64,3)*34)*(.42+.58*Math.sin(i*5.1)**2)
          return <rect key={i} x={10+i*4} y={49-h/2} height={h} width="2.4" rx="1.2" fill={i<24?"#80e6c9":i<49?"#ebfffa":"#cac6ff"}/>
        })}
        {[0,4,8,12].map((n,i)=><text key={i} x={6+99*i} y="110" textAnchor={i===0?"start":i===3?"end":"middle"} fill="#d3e5e6" fontSize="11">{n}s</text>)}
      </svg>
      <p>In this example, the amber outline marks 4–8 seconds for review. A highlighted clip can contain several stutters or none at all.</p>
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

function App() {
  const [info,setInfo]=useState<Info|null>(null)
  const [consent,setConsent]=useState(false)
  const [gemini,setGemini]=useState(false)
  const guarded=info?.detector==="M9 Guarded"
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
  const workspace=useRef<HTMLElement>(null)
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
    setError("");setData(null);setFile(null);setConsent(false);setGemini(false)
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
        setData(await analyzeDemo(pcm,info.max_seconds,info.high??threshold,task.signal,setProgress,gemini && info.gemini_reports===true,guarded))
      } else {
        const form=new FormData()
        form.append("file",file)
        const r=await fetch("/predict?threshold="+threshold,{method:"POST",body:form})
        const body=await r.json()
        if(!r.ok){setError(typeof body.detail==="string"?body.detail:"Could not analyze this recording.");return}
        setData(body)
      }
      requestAnimationFrame(()=>{
        const summary=document.querySelector<HTMLElement>(".summary")
        summary?.focus({preventScroll:true})
        summary?.scrollIntoView({block:"start"})
      })
    } catch(e){
      if(!task.signal.aborted)setError(e instanceof Error && e.constructor===Error?e.message:"Could not reach Vaani. Please try again shortly.")
    } finally{controller.current=null;setProgress(null);setBusy(false)}
  }
  return <>
    <header><div className="wrap top">
      <div className="brand"><img src={mark} width="40" height="40" alt=""/>Vaani</div>
      <nav><a href="#analysis" aria-current="page">Analyze</a>
      <button onClick={()=>more("Research")}>Research</button>
      <button onClick={()=>more("About")}>About</button></nav>
      <div className={"status"+(info&&!offline?" on":"")} role="status"><i/>{offline?"Reconnecting":info?"Model ready":"Connecting"}</div>
    </div></header>
    <main className="wrap" id="analysis">
      <div className="intro">
        <h1>Review speech for signs of stuttering</h1>
        <p>Find moments to replay, listen in context and download a summary.</p>
      </div>
      <div className="layout">
        <section className="card workspace" aria-label="Recording" ref={workspace} tabIndex={-1}>
          {demo && <p className="sample-rule"><ShieldCheck size={18}/> Use adult samples only. Keep children’s voices and patient recordings private.</p>}
          <div className="tabs" role="group" aria-label="Audio source">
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
            <audio ref={audio} src={source} controls/>
            <small>{(file.size/1024/1024).toFixed(2)} MiB</small>
          </div>}
          <div className="row limits"><span><Clock3/> 4 sec – {secondsLimit%60===0?secondsLimit/60+" min":secondsLimit+" sec"}</span><span>Up to {fileLimit} MiB</span></div>
          {demo && secondsLimit===60 && !busy && <p className="estimate">Longer recordings can take several minutes. Keep this tab open.</p>}
          {!guarded && <details>
            <summary><SlidersHorizontal/> Advanced settings <b>{threshold!==.5?"Custom":""}</b><ChevronDown/></summary>
            <p>Detection threshold <strong>{threshold.toFixed(2)}</strong></p>
            <input aria-label="Detection threshold" type="range" min=".1" max=".9" step=".05" value={threshold} disabled={busy}
              onChange={e=>{setThreshold(+e.target.value);setData(null)}}/>
            <p>Lower values flag more windows. The research default is 0.50.</p>
          </details>}
          {error && <div className="error" role="alert"><AlertCircle/>{error}</div>}
          {demo && file && <label className="consent">
            <input type="checkbox" disabled={busy} checked={consent} onChange={e=>setConsent(e.target.checked)}/>
            I am 18 or older and have permission to send this adult voice sample to Vaani’s server for non-clinical research.
          </label>}
          {demo && info?.gemini_reports && file && <div className="gemini-choice">
            <label className="consent">
              <input type="checkbox" disabled={busy} checked={gemini} onChange={e=>setGemini(e.target.checked)}/>
              <span><strong>Generate a Gemini report for this recording</strong><br/>
                I confirm this is a non-sensitive adult research sample and agree to share its model scores, flags, timing and threshold with Google.</span>
            </label>
            <p>Optional. No audio or filename is sent to Google. Free-tier data may be reviewed by people and used to improve Google products. Exclude patient, personal and confidential data.</p>
            <p>For professional research in <a href="https://aistudio.google.com/docs/available-regions" target="_blank" rel="noreferrer">eligible regions</a> outside the EEA, UK and Switzerland. Leave unchecked for a Vaani-only report.</p>
          </div>}
          {progress && <div className="progress" role="status">
            <div className="row"><strong>{Math.floor(100*progress.done/progress.total)}% complete</strong>
              <button className="text" onClick={()=>controller.current?.abort()}>Cancel</button></div>
            <progress aria-label="Analysis progress" value={progress.done} max={progress.total}/>
            <small>{progress.waiting?"Server busy. Retrying automatically…":"About "+time(progress.remaining)+" remaining"} · Keep this tab open</small>
          </div>}
          <button className="primary" disabled={busy||!file||!info||offline||(demo&&!consent)} onClick={analyze}>
            {busy?<><LoaderCircle className="spin"/> Analyzing speech…</>:<>Analyze speech <ArrowRight/></>}
          </button>
          {(!info||offline)&&<p className="connection" role="status">Waiting for the analysis server. You can choose a recording while it starts.</p>}
        </section>
        <Guide demo={demo} more={()=>more("Understanding results")}/>
      </div>
      {data && <Results data={data} audio={audio} onReset={()=>{
        workspace.current?.focus({preventScroll:true})
        workspace.current?.scrollIntoView({block:"start"})
      }}/>}
      <footer><span><Monitor/> Vaani v1.1 · {demo?"Public research demo":"Local research tool"} {info?" · "+(info.device==="cuda"?"GPU":"CPU"):""}{guarded?" · M9 Guarded":info?.precision==="int8"?" · INT8":""}</span>
        <span>For research use only. Results cannot diagnose a speech disorder.</span></footer>
    </main>
    <dialog ref={dialog} aria-label={page}>
      <div className="row"><h2>{page}</h2><button aria-label="Close" onClick={()=>dialog.current?.close()}><X/></button></div>
      {page==="About"?<>
        <p>Vaani is a stuttering detection research project. Its goal is to help clinicians locate possible stuttering in children’s speech. The public demo accepts non-sensitive adult samples only.</p>
        <p>Version 1.1 highlights four-second clips for listening. It cannot count individual stutters or reliably tell repetitions, prolongations and blocks apart.</p>
        <p>{guarded?"M9 Guarded combines two acoustic models and marks uncertain clips separately.":"This version uses a trained WavLM-Large model with fixed linguistic inputs."} Vaani does not transcribe speech or save recordings.</p>
        {demo && <p>With your separate permission, Gemini writes a new summary from this recording’s predictions. Google receives clip and overlapping window scores, timing, highlights and the threshold. Vaani sends no audio or filename to Google. Generated text can be wrong. Check the clips yourself.</p>}
        {!demo && <a className="text" href="/docs" target="_blank" rel="noreferrer">Local API documentation <ArrowUpRight/></a>}
      </>:page==="Research"?<>
        {guarded?<p>On 23 Project Boli recordings, M9 highlighted 89 of 167 usable windows with a labeled pattern and 75 of 371 without one. It was uncertain about 357 of 538 usable windows, including 76 with a labeled pattern. Two more windows failed the audio check.</p>:<>
        <p>Training starts with SEP-28k speech clips. The second stage uses time-aligned annotations from 23 UCLASS recordings by 20 speakers, including adults.</p>
        <p>We tested 638 four-second windows from four held-out speakers at the default threshold. Most windows contained disfluencies.</p>
        {info?.precision==="int8"
          ? <p>The web model highlighted 514 of 567 positive windows. It also highlighted 41 of 71 negative windows. Listen to the recording to check each suggestion.</p>
          : <p>The original full-precision model highlighted 539 of 567 positive windows and 42 of 71 negative windows with fixed linguistic inputs.</p>}</>}
        <p>These figures measure four-second windows. They cannot tell us how accurately Vaani counts individual stutters. Results may differ for other speakers or recording conditions.</p>
      </>:<>
        <p>Personal shows consecutive clips starting at 0, 4, 8 seconds and so on. Amber marks possible stuttering. Green means no clear signs. Purple indicates uncertainty. Gray clips could not be scored. All clips can be replayed.</p>
        <p>Research adds overlapping windows starting at 2, 6, 10 seconds and so on. Each score represents how strongly the model associates one four-second window with stuttering-like disfluency. It cannot identify the exact moment of an event.</p>
        <p>The flagged share divides highlighted windows by all scored windows, including uncertain ones. Overlapping windows can flag the same event twice. Unusable audio and partial windows at the end are skipped.</p>
        <p>Use the timeline to listen to the original speech. These scores cannot determine clinical severity.</p>
      </>}
    </dialog>
  </>
}
createRoot(document.getElementById("root")!).render(<App/>)
