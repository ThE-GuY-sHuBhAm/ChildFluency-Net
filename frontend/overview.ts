import type { Result } from "./chunks"

export type Span = {start:number; end:number; kind:"review"|"clear"|"unscored"}
export const labels = {review:"Listen again", clear:"No highlight", unscored:"Not analyzed"}
export const time = (seconds:number) => {
  const n=Math.floor(seconds)
  const tenths=Math.floor((seconds-n)*10+1e-6)
  return Math.floor(n/60)+":"+String(n%60).padStart(2,"0")+(tenths?"."+tenths:"")
}
export const range = (s:Pick<Span,"start"|"end">) => time(s.start)===time(s.end)
  ? "Under 0.1 s at "+time(s.start) : time(s.start)+" - "+time(s.end)
export const caution = "Vaani can miss speech patterns or highlight ordinary pauses. This research tool cannot diagnose stuttering or tell you how severe it is."

export function overview(data:Result) {
  const duration=data.duration_sec
  const windows=data.window_scores
  // Partition at actual window boundaries. A highlighted window has priority
  // over a lower-scoring neighbor. No coverage means no interpretation.
  const edges=[...new Set([0,duration,...windows.flatMap(w=>[w.start_sec,w.end_sec])])].sort((a,b)=>a-b)
  const spans:Span[]=[]
  for(let i=1;i<edges.length;i++){
    const start=edges[i-1], end=edges[i]
    const covering=windows.filter(w=>w.start_sec<end && w.end_sec>start)
    const kind=covering.some(w=>w.prediction==="SLD")?"review":covering.length?"clear":"unscored"
    const last=spans.at(-1)
    if(last?.kind===kind) last.end=end
    else spans.push({start,end,kind})
  }
  const highlights=spans.filter(s=>s.kind==="review")
  const count=highlights.length
  const gaps=spans.some(s=>s.kind==="unscored")
  const custom=Math.abs(data.threshold-0.5)>0.000001
  const headline=count===0?"No sections highlighted":count===1?"One section to listen to again":count+" sections to listen to again"
  const summary=count
    ?"Vaani picked up sounds that may be breaks in the flow of speech. Each highlight includes surrounding audio so you can hear it in context."
    :"Vaani found no clear signs of a break in speech flow in the parts it checked. You may still notice something when you listen back."
  const notes=[
    ...(gaps?["Gray areas were too quiet or too short to analyze."]:[]),
    ...(custom?["You used a custom sensitivity setting. Changing it can change the highlights."]:[])
  ]
  const tips=[
    count?"Replay the highlighted audio. What do you hear, and how did speaking feel?":"Listen back at your own pace. How did speaking feel to you?",
    gaps?"For a clearer sample, try recording again in a quiet room, close to the microphone.":"If you want another example, try a new recording in a quiet room using your usual speaking voice.",
    "If you have concerns about your speech, consider talking with a speech-language professional."
  ]
  return {duration,spans,highlights,headline,summary,notes,tips}
}
export type Overview = ReturnType<typeof overview>
