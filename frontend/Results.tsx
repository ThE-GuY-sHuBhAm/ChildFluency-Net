import { useEffect, useMemo, useState, type RefObject } from "react"
import { BookOpen, ChartColumn, Download, Headphones, Play, Printer, Square } from "lucide-react"
import type { Result } from "./chunks"
import { caution, labels, overview, range, time, type Span } from "./overview"

const pct = (n:number) => (n*100).toFixed(1)+"%"
function save(blob:Blob,name:string) {
  const link=document.createElement("a")
  link.href=URL.createObjectURL(blob)
  link.download=name
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}

export function Results({data,audio}:{data:Result;audio:RefObject<HTMLAudioElement|null>}) {
  const guide=useMemo(()=>overview(data),[data])
  const [research,setResearch]=useState(false)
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
  const clips=guide.highlights.length?guide.highlights:[{start:0,end:guide.duration}]
  async function downloadReport(){
    setSaving(true);setError("")
    try{
      const {createReport}=await import("./report")
      const bytes=await createReport(guide)
      save(new Blob([new Uint8Array(bytes)],{type:"application/pdf"}),"vaani-personal-report.pdf")
    }catch{setError("The PDF could not be created. Please try again or use your browser’s Print option.")}
    finally{setSaving(false)}
  }
  return <section className="card summary" aria-label="Analysis results">
    <div className="row result-nav">
      <div className="tabs" role="group" aria-label="Results view">
        <button aria-pressed={!research} onClick={()=>setResearch(false)}><BookOpen/> Personal</button>
        <button aria-pressed={research} onClick={()=>setResearch(true)}><ChartColumn/> Research</button>
      </div>
      {!research && <button className="outline" disabled={saving} onClick={downloadReport}><Download/>{saving?"Preparing PDF…":"Download PDF"}</button>}
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    {research?<Research data={data} seek={play}/>:<>
      <div className="listening">
        <div className="eyebrow"><Headphones/> Your speech overview · {time(guide.duration)}</div>
        <h2 aria-live="polite">{guide.headline}</h2>
        <p>{guide.summary}</p>
        {guide.notes.map(note=><p key={note}>{note}</p>)}
      </div>
      <h3>Listening timeline</h3>
      <p>Choose a section to play it. Select it again to stop.</p>
      <div className="track" role="group" aria-label="Recording sections">
        {guide.spans.map(s=>{
          const name=(active(s)?"Stop":"Play")+" "+range(s)+", "+labels[s.kind]
          return <button key={s.start} className={s.kind} style={{flexGrow:s.end-s.start}}
            title={name} aria-label={name} aria-pressed={active(s)} onClick={()=>play(s.start,s.end)}/>
        })}
      </div>
      <div className="row scale"><span>0:00</span><span>{time(guide.duration)}</span></div>
      <div className="legend">{(["review","clear","unscored"] as const).map(k=>
        <span key={k}><i className={k}/>{labels[k]}</span>)}</div>
      {playing && <button className="text now" onClick={()=>audio.current?.pause()}><Square/> Stop playback · {range(playing)}</button>}
      <div className="followup">
        <div><h3>{guide.highlights.length?"Highlights":"Listen back"}</h3>
          {clips.map((s,i)=>
            <button key={s.start} className="listen" onClick={()=>play(s.start,s.end)}>
              {active(s)?<Square/>:<Play/>}
              <span>{active(s)?"Stop":"Play"} {guide.highlights.length?"section "+(i+1):"recording"}</span>
              <b>{range(s)}</b>
            </button>)}
        </div>
        <div><h3>What you can do next</h3>
          <ol>{guide.tips.map(tip=><li key={tip}>{tip}</li>)}</ol>
        </div>
      </div>
      <p className="caution">{caution}</p>
    </>}
  </section>
}

function Research({data,seek}:{data:Result;seek:(s:number)=>void}) {
  const [selected,setSelected] = useState(0)
  const score = data.window_scores[selected]
  function download() {
    const rows = data.window_scores.map(w=>[w.start_sec,w.end_sec,w.sld_prob,data.threshold,w.prediction].join(","))
    save(new Blob([["start_sec,end_sec,score,threshold,result", ...rows].join("\n")], {type:"text/csv"}),"vaani-windows.csv")
  }
  return <section className="research" aria-live="polite">
    <div className="row"><h2><span className="print-name">Vaani · </span>Research results</h2><div className="row">
      <button className="outline" onClick={download}><Download/> CSV</button>
      <button className="outline" onClick={()=>window.print()}><Printer/> Print research</button></div></div>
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
