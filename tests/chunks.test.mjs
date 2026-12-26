import test from "node:test"
import assert from "node:assert/strict"
import { analyzeDemo, requestReport } from "../frontend/chunks.ts"

const pcm = seconds => new ArrayBuffer(seconds*32000)
const run = (seconds, report=()=>{}, signal=new AbortController().signal) =>
  analyzeDemo(pcm(seconds),8,0.65,signal,report)
const reply = (start, duration) => Response.json({
  window_scores:Array.from({length:1+(duration-4)/2},(_,i)=>({
    start_sec:2*i,end_sec:2*i+4,sld_prob:start===54?0.8:0.4,
    prediction:start===54?"SLD":"below_threshold"
  }))
})

test("one minute uses ten sequential requests and scores every window exactly once",async t=>{
  const lengths=[], progress=[]
  const sample=pcm(60)
  for(let i=0;i<60;i++) new Uint8Array(sample,i*32000,32000).fill(i)
  t.mock.method(globalThis,"fetch",async (url,{body,headers})=>{
    assert.equal(url,"/predict?threshold=0.65")
    assert.equal(headers["X-Vaani-Consent"],"adult-sample")
    const start=lengths.length*6
    assert.equal(new Uint8Array(body)[0],start)
    lengths.push(body.byteLength/32000)
    return reply(start,lengths.at(-1))
  })
  const result=await analyzeDemo(sample,8,.65,new AbortController().signal,p=>progress.push(p.done))
  assert.deepEqual(lengths,[8,8,8,8,8,8,8,8,8,6])
  assert.deepEqual(progress,[0,3,6,9,12,15,18,21,24,27])
  assert.deepEqual(result.window_scores.map(w=>w.start_sec),Array.from({length:29},(_,i)=>2*i))
  assert.equal(result.window_scores.at(-1).end_sec,60)
  assert.equal(result.positive_rate,2/29)
  assert.ok(Math.abs(result.mean_window_score-(27*.4+2*.8)/29)<1e-8)
})

test("duration limits and trailing partial windows",async t=>{
  const fetch=t.mock.method(globalThis,"fetch",async(_,{body})=>reply(0,body.byteLength/32000))
  await assert.rejects(run(3.99),RangeError)
  await assert.rejects(run(60.01),RangeError)
  assert.equal(fetch.mock.callCount(),0)
  for(const seconds of [4,5.5,6,8,9.9,10,11,15,30,59.5,60]){
    const r=await run(seconds)
    assert.equal(r.duration_sec,seconds)
    assert.equal(r.window_scores.length,Math.floor((seconds-4)/2)+1)
  }
})

test("silence preserves gaps, other errors stop the analysis",async t=>{
  let count=0
  t.mock.method(globalThis,"fetch",async()=>{
    if(++count===2)return reply(6,8)
    return new Response(null,{status:422,headers:{"X-Vaani-Silence":"1"}})
  })
  const result=await run(20)
  assert.deepEqual(result.window_scores.map(w=>w.start_sec),[6,8,10])
  await assert.rejects(run(12),/No audible/)
  globalThis.fetch.mock.mockImplementation(async()=>Response.json({detail:"Invalid audio"},{status:422}))
  await assert.rejects(run(12),/Invalid audio/)
})

test("quota waits and retries the same chunk, cancellation stops further requests",async t=>{
  const task=new AbortController()
  let count=0
  t.mock.method(globalThis,"fetch",async()=>{
    if(++count===1)return new Response(null,{status:429,headers:{"Retry-After":"1"}})
    return reply(0,8)
  })
  const states=[]
  assert.equal((await run(8,p=>states.push(p.waiting))).n_windows_total,3)
  assert.deepEqual(states,[false,true,false])
  await assert.rejects(run(60,p=>{if(p.done===3)task.abort()},task.signal),{name:"AbortError"})
  assert.equal(count,3)
})

test("no opt-in means no reference or report request",async t=>{
  const fetch=t.mock.method(globalThis,"fetch",async(_,options)=>{
    assert.equal(options.headers["X-Vaani-Report"],undefined)
    return reply(0,4)
  })
  const result=await run(4)
  assert.equal(result.reportReference,undefined)
  assert.equal(await requestReport(result,new AbortController().signal),null)
  assert.equal(fetch.mock.callCount(),1)
})
test("opt-in joins chunks in sequence and sends only the final reference and duration",async t=>{
  let count=0
  const signal=new AbortController().signal
  t.mock.method(globalThis,"fetch",async(url,{headers,body})=>{
    assert.equal(headers["X-Vaani-Report"],"adult-nonsensitive-research")
    if(url==="/report"){
      assert.deepEqual(JSON.parse(body),{reference:"ref3",duration_seconds:20})
      return Response.json({summary:"The opening clip is highlighted. Replay at 0:00."})
    }
    assert.equal(headers["X-Vaani-Reference"],count?"ref"+count:undefined)
    count++
    const r=count===2?new Response(null,{status:422,headers:{"X-Vaani-Silence":"1"}}):reply(0,8)
    r.headers.set("X-Vaani-Reference","ref"+count)
    return r
  })
  const result=await analyzeDemo(pcm(20),8,.5,signal,()=>{},true)
  assert.equal(result.reportReference,"ref3")
  assert.match(await requestReport(result,signal),/0:00/)
  globalThis.fetch.mock.mockImplementation(async()=>new Response(null,{status:503}))
  assert.equal(await requestReport(result,signal),null)
})
test("guarded mode returns a playable check-audio result for unusable input",async t=>{
  t.mock.method(globalThis,"fetch",async()=>new Response(null,{status:422,headers:{"X-Vaani-Silence":"1"}}))
  const result=await analyzeDemo(new ArrayBuffer(8*32000),8,.775,new AbortController().signal,()=>{},false,true)
  assert.deepEqual(result.window_scores,[])
  assert.equal(result.positive_rate,0)
  assert.equal(result.duration_sec,8)
})
