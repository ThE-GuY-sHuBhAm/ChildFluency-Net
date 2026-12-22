type Score = { start_sec: number; end_sec: number; sld_prob: number; prediction: string }
export type Result = {
  duration_sec: number; processing_time_sec: number; n_windows_total: number
  n_windows_positive: number; positive_rate: number; threshold: number
  window_scores: Score[]; mean_window_score: number
}
export type Progress = { done:number; total:number; remaining:number; waiting:boolean }

const bytesPerSecond = 16000 * 2
const width = 4, stride = 2

function wait(ms:number, signal:AbortSignal) {
  return new Promise<void>((resolve,reject)=>{
    signal.throwIfAborted()
    const cancel = () => { clearTimeout(timer); reject(signal.reason) }
    const timer = setTimeout(()=>{
      signal.removeEventListener("abort", cancel)
      resolve()
    },ms)
    signal.addEventListener("abort",cancel,{once:true})
  })
}

async function sendChunk(body:ArrayBuffer, threshold:number, signal:AbortSignal, waiting:(busy:boolean)=>void): Promise<Score[]> {
  for(let attempt=0; ; attempt++){
    signal.throwIfAborted()
    const response = await fetch("/predict?threshold="+threshold,{
      method:"POST", body, signal,
      headers:{"Content-Type":"application/octet-stream","X-Vaani-Consent":"adult-sample"}
    })
    if(response.status===422 && response.headers.get("X-Vaani-Silence")==="1") return []
    if(response.status===429 && attempt<12){
      const seconds=Math.min(61,Math.max(1,Number(response.headers.get("Retry-After"))||5))
      waiting(true)
      await wait(seconds*1000,signal)
      waiting(false)
      continue
    }
    const result=await response.json()
    if(!response.ok) throw new Error(typeof result.detail==="string"?result.detail:"Could not analyze this recording.")
    return result.window_scores
  }
}

export async function analyzeDemo(pcm:ArrayBuffer, requestLimit:number, threshold:number,
  signal:AbortSignal, report:(p:Progress)=>void):Promise<Result> {
  const duration=pcm.byteLength/bytesPerSecond
  if(duration<width || duration>60 || requestLimit<width)
    throw new RangeError("Choose a recording between 4 and 60 seconds.")
  const total=1+Math.floor((duration-width)/stride)
  const perRequest=1+Math.floor((requestLimit-width)/stride)
  const scores:Score[]=[]
  const start=performance.now()
  const elapsed=()=> (performance.now()-start)/1000
  // Partition window starts, not raw samples. Adjacent requests share two
  // seconds of context, but no window is counted twice.
  for(let done=0;done<total;done+=perRequest){
    const count=Math.min(total-done,perRequest)
    const offset=done*stride
    const end=offset+(count-1)*stride+width
    const chunk=pcm.slice(offset*bytesPerSecond,end*bytesPerSecond)
    const progress={done,total,remaining:Math.ceil((total-done)*(done?elapsed()/done:10)),waiting:false}
    report(progress)
    const windows=await sendChunk(chunk,threshold,signal,waiting=>report({...progress,waiting}))
    for(const w of windows){
      scores.push({...w,start_sec:offset+w.start_sec,end_sec:offset+w.end_sec})
    }
  }
  if(!scores.length) throw new Error("No audible windows found. Try a clearer recording.")
  const positive=scores.filter(w=>w.prediction==="SLD").length
  return {duration_sec:duration,processing_time_sec:Number(elapsed().toFixed(2)),threshold,
    n_windows_total:scores.length,n_windows_positive:positive,positive_rate:positive/scores.length,
    window_scores:scores,mean_window_score:scores.reduce((sum,w)=>sum+w.sld_prob,0)/scores.length}
}
