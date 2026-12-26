import type { Result } from "./chunks"

export type Span = {start:number; end:number; kind:"review"|"clear"|"uncertain"|"unscored"; score:number|null}
export const labels = {review:"Possible stuttering", clear:"No clear signs", uncertain:"Uncertain", unscored:"Check audio"}

// The shared audio is a playback shortcut, never an estimated event boundary.
export function overlaps(data:Result) {
  const starts=new Set(data.window_scores.filter(w=>w.prediction==="SLD" && w.end_sec===w.start_sec+4)
    .map(w=>w.start_sec))
  return [...starts].filter(t=>starts.has(t-2)).sort((a,b)=>a-b).map(start=>({start,end:start+2}))
}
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
      clips.push({start,end,kind:w.prediction==="SLD"?"review":w.prediction==="uncertain"?"uncertain":"clear",score:w.sld_prob})
    }
  }
  const highlights=clips.filter(s=>s.kind==="review")
  const count=highlights.length
  const skipped=clips.filter(s=>s.kind==="unscored")
  const analyzed=clips.length-skipped.length
  const uncertain=clips.filter(s=>s.kind==="uncertain").length
  const counts={review:count,clear:analyzed-count-uncertain,uncertain,unscored:skipped.length}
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
    uncertain===analyzed?"Vaani was unsure about every clip it checked.":
    !count && uncertain?"Some clips were uncertain. None were marked for possible stuttering.":
    !count?"Vaani found no clear signs of stuttering in the clips it checked.":
    analyzed===1?"Vaani found possible signs of stuttering in the only clip it checked.":
    "Possible signs of stuttering appeared in "+frequency+"."
  const joined=ranges.length<2?ranges[0]:ranges.slice(0,-1).join(", ")+" and "+ranges.at(-1)
  const timing=!analyzed?"Check that the recording contains audible speech and try again.":
    !count && uncertain?"An uncertain result means Vaani could not tell whether the speech contained signs of stuttering.":
    !count?"Vaani checked "+analyzed+" four-second "+(analyzed===1?"clip.":"clips.")+" Some moments of stuttering can go undetected.":
    ranges.length===1?"The marked part of the recording runs from "+joined+".":
    ranges.length>8?"The marked clips cover "+ranges.length+" separate parts of the recording. Their times are listed below.":
    "The marked clips fall into "+ranges.length+" separate parts of the recording ("+joined+")."
  const split=gemini?.indexOf(". ")??-1
  const generated=!!gemini && (!uncertain || count>0) && split>0 && split<=96 && !gemini.includes("?")
  const headline=generated?gemini.slice(0,split+1):finding
  const summary=generated?gemini.slice(split+2):timing
  const explanation=[
    uncertain?uncertain+" of "+analyzed+" checked clips "+(uncertain===1?"was":"were")+" uncertain. These clips are shown in purple.":"",
    count?"The clip count cannot tell us exactly how many times the speaker stuttered.":""
  ].filter(Boolean).join(" ")
  const notes:string[]=[]
  if(skipped.some(s=>s.end-s.start===4))notes.push("Clips marked “Check audio” had too little usable sound to score.")
  if(duration%4)notes.push("The last clip is shorter than four seconds. You can listen to it, but Vaani could not check it.")
  if(!count && data.window_scores.some(w=>w.prediction==="SLD" && w.start_sec%4!==0))
    notes.push("Research shows a highlight across a clip boundary. Open that view to hear it.")
  if(!data.guarded && Math.abs(data.threshold-.5)>.000001)notes.push("A custom sensitivity setting changed the threshold for highlights.")
  return {duration,clips,highlights,counts,headline,summary,sections,generated,explanation,notes}
}
export type Overview = ReturnType<typeof overview>
export const kinds=["review","uncertain","clear","unscored"] as const
export const clipLabel=(s:Span)=>s.end-s.start<4?"Too short":labels[s.kind]
export const barHeight=(s:Span)=>s.score===null?10:Math.max(5,100*s.score)
