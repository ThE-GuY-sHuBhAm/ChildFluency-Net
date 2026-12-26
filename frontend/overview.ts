import type { Result } from "./chunks"

export type Span = {start:number; end:number; kind:"review"|"clear"|"unscored"; score:number|null}
export const labels = {review:"Listen again", clear:"No highlight", unscored:"Not analyzed"}
// Preserve the original clip number and time when narrowing the listening list.
export function listeningList(clips:Span[], markedOnly:boolean) {
  return clips.map((clip,i)=>({clip,number:i+1}))
    .filter(({clip})=>!markedOnly || clip.kind==="review")
}
export const time = (seconds:number) => {
  const n=Math.floor(seconds)
  const tenths=Math.floor((seconds-n)*10+1e-6)
  return Math.floor(n/60)+":"+String(n%60).padStart(2,"0")+(tenths?"."+tenths:"")
}
export const range = (s:Pick<Span,"start"|"end">) => time(s.start)===time(s.end)
  ? "Under 0.1 s at "+time(s.start) : time(s.start)+" - "+time(s.end)
export const caution = "Vaani can miss speech patterns or highlight ordinary pauses. This research tool cannot diagnose stuttering or tell you how severe it is."

export function overview(data:Result, gemini?:string|null) {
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
  // Group only adjacent marked clips. Unscored intervals also break a section.
  const sections:{start:number;end:number}[]=[]
  for(const {start,end} of highlights){
    const previous=sections.at(-1)
    if(previous?.end===start)previous.end=end
    else sections.push({start,end})
  }
  const ranges=sections.map(s=>time(s.start)+" to "+time(s.end))
  const frequency=count+" of "+analyzed+" four-second "+(analyzed===1?"clip":"clips")
  const finding=!analyzed?"No complete four-second clip could be checked.":
    !count?"Vaani found no clear signs of stuttering in the clips it checked.":
    analyzed===1?"Vaani found possible signs of stuttering in the only clip it checked.":
    "Possible signs of stuttering appeared in "+frequency+"."
  const joined=ranges.length<2?ranges[0]:ranges.slice(0,-1).join(", ")+" and "+ranges.at(-1)
  const timing=!analyzed?"The audio was too quiet or too short to assess.":
    !count?"Vaani checked "+analyzed+" four-second "+(analyzed===1?"clip.":"clips.")+" Some moments of stuttering can go undetected.":
    ranges.length===1?"The marked part of the recording runs from "+joined+".":
    ranges.length>8?"The marked clips cover "+ranges.length+" separate parts of the recording. Their times are listed below.":
    "The marked clips fall into "+ranges.length+" separate parts of the recording ("+joined+")."
  const split=gemini?.indexOf(". ")??-1
  const generated=!!gemini && split>0 && split<=96 && !gemini.includes("?")
  const headline=generated?gemini.slice(0,split+1):finding
  const summary=generated?gemini.slice(split+2):timing
  const explanation=count?"The clip count cannot tell us exactly how many times the speaker stuttered.":""
  const notes:string[]=[]
  if(skipped.some(s=>s.end-s.start===4))notes.push("Clips marked too quiet have no score.")
  if(duration%4)notes.push("The last clip is shorter than four seconds. You can listen to it, but Vaani could not check it.")
  if(!count && data.window_scores.some(w=>w.prediction==="SLD" && w.start_sec%4!==0))
    notes.push("Research shows a highlight across a clip boundary. Open that view to hear it.")
  if(Math.abs(data.threshold-.5)>.000001)notes.push("A custom sensitivity setting changed the threshold for highlights.")
  return {duration,clips,highlights,counts,headline,summary,sections,generated,explanation,notes}
}
export type Overview = ReturnType<typeof overview>
export const kinds=["review","clear","unscored"] as const
export const clipLabel=(s:Span)=>s.end-s.start<4?"Too short":s.kind==="unscored"?"Too quiet":labels[s.kind]
export const barHeight=(s:Span)=>s.score===null?10:Math.max(5,100*s.score)
