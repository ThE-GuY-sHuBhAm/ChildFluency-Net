import { useEffect, useMemo, useState, type RefObject } from "react"
import { BookOpen, ChartColumn, Download, Headphones, Play, Printer, Square } from "lucide-react"
import { requestReport, type Result } from "./chunks"
import { barHeight, caution, clipLabel, kinds, labels, listeningList, overlaps, overview, range, time, type Span } from "./overview"

const pct = (n:number) => (n*100).toFixed(1)+"%"
function save(blob:Blob,name:string) {
  const link=document.createElement("a")
  link.href=URL.createObjectURL(blob)
  link.download=name
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}

export function Results({data,audio,onReset}:{data:Result;audio:RefObject<HTMLAudioElement|null>;onReset:()=>void}) {
  const [report,setReport]=useState<string|null|undefined>(undefined)
  useEffect(()=>{
    if(!data.reportReference)return
    const controller=new AbortController()
    let current=true
    // A reference is single use. Skip a mount immediately cleaned up by React.
    const start=setTimeout(()=>{
      requestReport(data,controller.signal).then(summary=>{if(current)setReport(summary)})
    },0)
    const timer=setTimeout(()=>controller.abort(),20000)
    return ()=>{current=false;clearTimeout(start);clearTimeout(timer);controller.abort()}
  },[data])
  const pending=!!data.reportReference && report===undefined
  const guide=useMemo(()=>overview(data,report),[data,report])
  const unavailable=(data.reportReference===null || report===null) &&
    (guide.counts.review>0 || guide.counts.uncertain===0)
  const [research,setResearch]=useState(false)
  const [annotations,setAnnotations]=useState<Record<number,string[]>>({})
  const [markedOnly,setMarkedOnly]=useState(false)
  const [playing,setPlaying]=useState<{start:number;end:number}|null>(null)
  const [error,setError]=useState("")
  const [saving,setSaving]=useState(false)
  useEffect(()=>{
    const player=audio.current
    if(!player)return
    function reset(){setPlaying(null)}
    player.addEventListener("pause",reset)
    return ()=>{player.removeEventListener("pause",reset);player.pause()}
  },[audio])
  useEffect(()=>{
    const player=audio.current
    if(!playing||!player)return
    const check=()=>{
      if(player.currentTime>=playing.end || player.currentTime<playing.start-.1)player.pause()
    }
    player.addEventListener("timeupdate",check)
    const id=setInterval(check,60)
    return ()=>{clearInterval(id);player.removeEventListener("timeupdate",check)}
  },[playing,audio])
  function play(start:number,end=start+4) {
    const player=audio.current
    if(!player)return
    setError("")
    if(playing?.start===start && playing.end===end){player.pause();return}
    player.currentTime=start
    setPlaying({start,end})
    player.play().catch(e=>{
      if(e.name==="AbortError")return
      setPlaying(null)
      setError("This browser can’t play the recording. Try a WAV file.")
    })
  }
  const active=(s:Pick<Span,"start"|"end">)=>playing?.start===s.start && playing.end===s.end
  const {clips}=guide
  async function downloadReport(){
    setSaving(true);setError("")
    try{
      const {createReport}=await import("./report")
      const bytes=await createReport(guide)
      save(new Blob([new Uint8Array(bytes)],{type:"application/pdf"}),"vaani-personal-report.pdf")
    }catch{setError("The PDF could not be created. Please try again or use your browser’s Print option.")}
    finally{setSaving(false)}
  }
  return <section className="card summary" aria-label="Analysis results" tabIndex={-1}>
    <div className="row result-nav">
      <div className="tabs" role="group" aria-label="Results view">
        <button aria-pressed={!research} onClick={()=>setResearch(false)}><BookOpen/> Personal</button>
        <button aria-pressed={research} onClick={()=>setResearch(true)}><ChartColumn/> Research</button>
      </div>
      {!research && <button className="outline" disabled={saving} onClick={downloadReport}><Download/>{saving?"Preparing PDF…":"Download PDF"}</button>}
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    {research?<Research data={data} seek={play} annotations={annotations} annotate={setAnnotations}/>:<>
      <div className="listening">
        <div className="row">
          <h2><Headphones/> Summary</h2>
          <small>{time(guide.duration)} recording</small>
        </div>
        <p className="finding">{guide.headline}</p>
        <p aria-live="polite">{guide.summary}</p>
        {guide.sections.length>0 && <div className="replay-sections" role="group" aria-label="Replay marked sections">
          {guide.sections.map((s,i)=>
            <button key={s.start} aria-pressed={active(s)} onClick={()=>play(s.start,s.end)}
              aria-label={(active(s)?"Stop":"Play")+" section "+(i+1)+", "+range(s)}>
              {active(s)?<Square/>:<Play/>}
              <span>{time(s.start)} – {time(s.end)}</span>
            </button>)}
        </div>}
        {guide.explanation && <p className="clip-count">{guide.explanation}</p>}
        {pending && <small role="status">Preparing your personalized summary…</small>}
        {unavailable && <small role="status">This summary uses your clip results directly because the AI report was unavailable.</small>}
      </div>
      <div className="row chart-title">
        <h3>Speech over time</h3>
        {playing && <button className="text now" onClick={()=>audio.current?.pause()}><Square/> Stop · {range(playing)}</button>}
      </div>
      <p>Select a bar to hear the clip. Amber marks possible stuttering. Purple means Vaani could not tell. Bar height shows the model score and cannot measure severity.</p>
      <div className="legend">{kinds.map(k=>
        <span key={k}><i className={k}/>{labels[k]} <b>{guide.counts[k]}</b></span>)}</div>
      <div className="track" role="group" aria-label="Clip playback">
        {clips.map((s,i)=>{
          const name=(active(s)?"Stop":"Play")+" clip "+(i+1)+", "+range(s)+", "+clipLabel(s)
          return <button key={s.start} title={name} aria-label={name} aria-pressed={active(s)}
            onClick={()=>play(s.start,s.end)}>
            <span className={s.kind} style={{height:barHeight(s)+"%"}}/>
            <b>{i+1}</b>
          </button>
        })}
      </div>
      <div className="row scale"><span>0:00</span><span>{time(guide.duration)}</span></div>
      {guide.notes.map(note=><p className="clip-note" key={note}>{note}</p>)}
      <div className="clip-heading row">
        <h3 aria-live="polite">{markedOnly?"Highlighted clips ("+guide.counts.review+")":"All clips ("+clips.length+")"}</h3>
        {guide.counts.review>0 && guide.counts.review<clips.length &&
          <button className="filter" aria-controls="clip-list" aria-pressed={markedOnly}
            onClick={()=>{audio.current?.pause();setMarkedOnly(!markedOnly)}}>Highlights only</button>}
      </div>
      <div className="clip-list" id="clip-list">
        {listeningList(clips,markedOnly).map(({clip:s,number})=>
          <button key={s.start} className="listen" aria-pressed={active(s)} onClick={()=>play(s.start,s.end)}
            aria-label={(active(s)?"Stop":"Play")+" clip "+number+", "+range(s)+", "+clipLabel(s)}>
            <span className="clip-play">{active(s)?<Square/>:<Play/>}</span>
            <span className="clip-id">Clip {number}<b>{range(s)}</b></span>
            <span className={"clip-status "+s.kind}>{clipLabel(s)}</span>
          </button>)}
      </div>
      <p className="caution">{guide.generated && "AI helped write this summary. " }{caution} Discuss any concerns with a speech-language professional.</p>
    </>}
    <div className="result-end">
      <button className="text" onClick={()=>{audio.current?.pause();onReset()}}>Back to recording</button>
    </div>
  </section>
}

function Research({data,seek,annotations,annotate}:{data:Result;seek:(s:number,e?:number)=>void;
  annotations:Record<number,string[]>;annotate:(a:Record<number,string[]>)=>void}) {
  const [selected,setSelected] = useState(0)
  const [showCues,setShowCues]=useState(false)
  const score = data.window_scores[selected]
  if(!score)return <p>Check audio. No complete windows could be scored. Play the recording in Personal or try a clearer sample.</p>
  const shared=overlaps(data)
  const checked=annotations[score.start_sec]||[]
  const status=(w:typeof score)=>w.prediction==="SLD"?labels.review:w.prediction==="uncertain"?labels.uncertain:labels.clear
  function download() {
    const rows = data.window_scores.map(w=>[w.start_sec,w.end_sec,w.sld_prob,data.threshold,w.prediction,
      showCues && w.repetition_cue?"experimental":"",(annotations[w.start_sec]||[]).join("|")].join(","))
    save(new Blob([["start_sec,end_sec,score,threshold,result,sound_repetition_cue,listener_notes", ...rows].join("\n")], {type:"text/csv"}),"vaani-windows.csv")
  }
  return <section className="research" aria-live="polite">
    <div className="row"><h2><span className="print-name">Vaani · </span>Research results</h2><div className="row">
      <button className="outline" onClick={download}><Download/> CSV</button>
      <button className="outline" onClick={()=>window.print()}><Printer/> Print research</button></div></div>
    <div className="metrics">
      <div>Flagged windows<b>{data.n_windows_positive} of {data.n_windows_total}</b></div>
      <div>Flagged share<b>{pct(data.positive_rate)}</b></div>
      <div>Mean score<b>{data.mean_window_score.toFixed(3)}</b></div>
      {data.guarded?<div>Uncertain<b>{data.window_scores.filter(w=>w.prediction==="uncertain").length}</b></div>
        :<div>Threshold<b>{data.threshold.toFixed(2)}</b></div>}
    </div>
    <div className="row"><strong>Window timeline</strong><small>{time(data.duration_sec)} audio · Analyzed in {data.processing_time_sec}s</small></div>
    <p>Research checks four seconds every two seconds, including windows that cross Personal clip boundaries. Select a bar to play it. {data.guarded && "M9 can mark a window below 0.775 when a sound repetition cue supports it."}</p>
    <div className="timeline">
      {data.window_scores.map((w,i)=><button key={w.start_sec}
        aria-pressed={i===selected} className={w.prediction==="SLD"?"flag":w.prediction==="uncertain"?"unsure":""}
        onClick={()=>{setSelected(i);seek(w.start_sec)}} title={time(w.start_sec)+" · "+pct(w.sld_prob)}
        aria-label={"Play window at "+w.start_sec+" seconds, "+status(w)+", score "+w.sld_prob.toFixed(3)}>
        <span style={{height:Math.max(4,100*w.sld_prob)+"%"}}/></button>)}
    </div>
    <div className="row detail"><span>{time(score.start_sec)} – {time(score.end_sec)} · {status(score)} · Score {score.sld_prob.toFixed(3)}</span>
      <button className="text" onClick={()=>seek(score.start_sec)}><Play/> Play window</button></div>
    {shared.length>0 && <div className="review-tools">
      <h3>Replay shared audio</h3>
      <p>Each pair of highlighted windows shares two seconds. These shortcuts let you listen more closely. The sound of interest may fall outside the overlap.</p>
      <div className="replay-sections">{shared.map(s=><button key={s.start} onClick={()=>seek(s.start,s.end)}>
        <Play/>{range(s)}</button>)}</div>
    </div>}
    <div className="review-tools">
      <h3>Listening notes · {time(score.start_sec)} – {time(score.end_sec)}</h3>
      <p>Mark what you hear in the selected four seconds. Your notes stay in this tab until you leave the results. CSV includes them in a separate column.</p>
      {["Repetition","Prolongation","Block","Unsure"].map(type=><label key={type}>
        <input type="checkbox" checked={checked.includes(type)} onChange={e=>annotate({...annotations,
          [score.start_sec]:e.target.checked?[...checked,type]:checked.filter(t=>t!==type)})}/>{type}
      </label>)}
      {data.guarded && <>
        <div><label><input type="checkbox" checked={showCues} onChange={e=>setShowCues(e.target.checked)}/>
          Show experimental sound repetition cues here and in CSV</label></div>
        {showCues && <p><strong>{score.repetition_cue?"Possible sound repetition.":"No repetition cue for this window."}</strong> On a 23-recording benchmark, only 16 of 29 cues matched a label and 74 labeled windows were missed. Block and prolongation suggestions are withheld because of frequent false alerts.</p>}
      </>}
    </div>
    <p>Only complete, audible windows are scored. Windows overlap, so the flagged share measures neither time spent stuttering nor the percentage of syllables affected.</p>
  </section>
}
