import type { Result } from "./chunks"

export type Span = {start:number; end:number; kind:"review"|"clear"|"unscored"; score:number|null}
export const labels = {review:"Listen again", clear:"No highlight", unscored:"Not analyzed"}
export const time = (seconds:number) => {
  const n=Math.floor(seconds)
  const tenths=Math.floor((seconds-n)*10+1e-6)
  return Math.floor(n/60)+":"+String(n%60).padStart(2,"0")+(tenths?"."+tenths:"")
}
export const range = (s:Pick<Span,"start"|"end">) => time(s.start)===time(s.end)
  ? "Under 0.1 s at "+time(s.start) : time(s.start)+" - "+time(s.end)
export const caution = "Vaani can miss speech patterns or highlight ordinary pauses. This research tool cannot diagnose stuttering or tell you how severe it is."

export type Suggestions = Partial<Record<"none"|"single"|"separate"|"run"|"all"|"early"|"late"|"both",string>>

export function overview(data:Result, suggestions:Suggestions={}) {
  const duration=data.duration_sec
  // Use only scores for the exact clip. Offset windows remain in Research.
  const windows=new Map(data.window_scores.map(w=>[w.start_sec,w]))
  const clips:Span[]=[]
  for(let start=0;start<duration;start+=4){
    const end=Math.min(start+4,duration)
    const w=windows.get(start)
    if(end-start<4 || !w || w.end_sec!==end){
      clips.push({start,end,kind:"unscored",score:null})
    }else{
      clips.push({start,end,kind:w.prediction==="SLD"?"review":"clear",score:w.sld_prob})
    }
  }
  const highlights=clips.filter(s=>s.kind==="review")
  const count=highlights.length
  const skipped=clips.filter(s=>s.kind==="unscored")
  const analyzed=clips.length-skipped.length
  const counts={review:count,clear:analyzed-count,unscored:skipped.length}
  const headline=!analyzed?"No complete clips scored":
    count+" of "+analyzed+" analyzed "+(analyzed===1?"clip":"clips")+" highlighted"
  const first=highlights[0]
  let run=0, longest=0, runEnd=0
  for(const clip of clips){
    run=clip.kind==="review"?run+1:0
    if(run>longest){longest=run;runEnd=clip.end}
  }
  // Only Vaani selects a pattern and inserts facts. The provider has no
  // access to these inputs, nor to the request that produced the prediction.
  const pattern=!count?"none":count===1?"single":longest>1?"run":
    count===analyzed?"all":"separate"
  const start=longest>1?runEnd-longest*4:first?.start??0
  const fallback=longest>1
    ?"Listen from "+time(start)+" to "+time(runEnd)+", where "+longest+" clips in a row were highlighted."
    :count?"Start at "+time(start)+" and listen for breaks in the flow of speech."
    :"Replay the "+time(duration)+" recording to check for moments it may have missed."
  const template=analyzed?suggestions[pattern]:undefined
  const cue=typeof template==="string" && template.length>0 && template.length<=101
    ?template.replace("{count}",String(longest)).replace("{start}",time(start)).replace("{end}",time(runEnd))
    :""
  const early=highlights.filter(s=>s.start<duration/2).length
  const timing=early===count?"early":early===0?"late":"both"
  const when={early:"the first half",late:"the second half",both:"both halves"}
  const observation=count>1?suggestions[timing]:undefined
  const timingLine=typeof observation==="string" && observation.length<=70?observation:""
  const fact=!count?"Vaani did not highlight any of the clips it checked.":
    count===1?"Vaani marked one clip for possible signs of stuttering.":
    timingLine||"Highlighted clips start in "+when[timing]+" of the recording."
  const summary=!analyzed?"You can still replay every clip below.":fact+" "+(cue||fallback)
  const source=cue||timingLine?"Gemini-assisted":"Vaani"
  const notes:string[]=[]
  if(skipped.some(s=>s.end-s.start===4))notes.push("Clips marked too quiet have no score.")
  if(duration%4)notes.push("The last clip is shorter than four seconds. You can replay it, but it has no score.")
  if(!count && data.window_scores.some(w=>w.prediction==="SLD" && w.start_sec%4!==0))
    notes.push("Research shows a highlight across a clip boundary. Open that view to hear it.")
  if(Math.abs(data.threshold-.5)>.000001)notes.push("A custom sensitivity setting changed the threshold for highlights.")
  return {duration,clips,highlights,counts,headline,summary,source,notes}
}
export type Overview = ReturnType<typeof overview>
export const kinds=["review","clear","unscored"] as const
export const clipLabel=(s:Span)=>s.end-s.start<4?"Too short":s.kind==="unscored"?"Too quiet":labels[s.kind]
export const barHeight=(s:Span)=>s.score===null?10:Math.max(5,100*s.score)
