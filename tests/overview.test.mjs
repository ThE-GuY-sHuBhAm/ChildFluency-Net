import test from "node:test"
import assert from "node:assert/strict"
import { overview, range, clipLabel, barHeight } from "../frontend/overview.ts"
import { createReport } from "../frontend/report.ts"
import { createRequire } from "node:module"
const { PDFDocument } = createRequire(new URL("../frontend/package.json",import.meta.url))("pdf-lib")

const sample=(duration,starts,positive=[],threshold=.5)=>({
  duration_sec:duration,threshold,
  window_scores:starts.map(start=>({start_sec:start,end_sec:start+4,
    sld_prob:positive.includes(start)?.8:.2, prediction:positive.includes(start)?"SLD":"below_threshold"}))
})

test("every clip is distinct, including adjacent highlights, quiet gaps and the final fraction",()=>{
  const data=sample(21.5,[16,2,4,6,10,0,14],[0,4,6,10,14])
  const original=structuredClone(data)
  const g=overview(data)
  assert.deepEqual(g.highlights.map(range),["0:00 - 0:04","0:04 - 0:08"])
  assert.deepEqual(g.clips.map(range),["0:00 - 0:04","0:04 - 0:08","0:08 - 0:12",
    "0:12 - 0:16","0:16 - 0:20","0:20 - 0:21.5"])
  assert.deepEqual(g.clips.map(clipLabel),["Listen again","Listen again","Too quiet","Too quiet","No highlight","Too short"])
  assert.deepEqual(g.clips.map(s=>s.score),[.8,.8,null,null,.2,null])
  assert.deepEqual(g.clips.map(barHeight),[80,80,10,10,20,10])
  assert.deepEqual(g.counts,{review:2,clear:1,unscored:3})
  assert.match(g.headline,/2 of 3/)
  assert.match(g.summary,/0:00 to 0:08/)
  assert.deepEqual(data,original)
})
test("a crossing highlight is explained without attributing it to either neighboring clip",()=>{
  const g=overview(sample(8,[0,2,4],[2]))
  assert.equal(g.highlights.length,0)
  assert.equal(g.counts.clear,2)
  assert.match(g.notes.join(" "),/boundary/)
  const offsetOnly=overview(sample(6,[2],[2]))
  assert.equal(offsetOnly.counts.unscored,2)
  assert.match(offsetOnly.headline,/No complete clips scored/)
  assert.equal(offsetOnly.counts.clear,0)
})
test("one minute gives 15 clips from 29 research windows at any threshold",()=>{
  const times=Array.from({length:29},(_,i)=>i*2)
  const none=overview(sample(60,times))
  assert.equal(none.counts.clear,15)
  assert.match(none.headline,/0 of 15/)
  const all=overview(sample(60,times,times,.1))
  assert.equal(all.highlights.length,15)
  assert.equal(range(all.clips.at(-1)),"0:56 - 1:00")
  assert.match(all.headline,/15 of 15/)
  assert.match(all.notes[0],/custom/)
})
test("a single clip and a shorter ending remain independently playable",()=>{
  const one=overview(sample(4,[0],[0]))
  assert.equal(one.clips.length,1)
  assert.match(one.headline,/1 of 1 analyzed clip highlighted/)
  assert.match(one.summary,/0:00/)
  const tiny=overview(sample(4.05,[0]))
  assert.equal(tiny.clips.length,2)
  assert.equal(tiny.clips[1].end,4.05)
  assert.equal(tiny.clips[1].score,null)
  assert.match(range(tiny.clips[1]),/Under/)
})
test("the personal PDF opens and fits a full minute on one page",async()=>{
  for(const duration of [4,59.5,60,300]){
    const positive=Array.from({length:Math.floor(duration/6)},(_,i)=>6*i)
    const model=overview(sample(duration,duration===4?[0]:positive,positive,.4))
    const bytes=await createReport(model)
    const pdf=await PDFDocument.load(bytes)
    assert.equal(pdf.getTitle(),"Vaani | Your speech overview")
    if(duration<=60)assert.equal(pdf.getPageCount(),1)
    else assert.ok(pdf.getPageCount()>=2)
  }
})

test("Gemini wording uses the recording's actual run and Vaani handles missing suggestions",async()=>{
  const input=sample(22,[0,4,8,12,16],[4,8,12])
  const local=overview(input)
  assert.equal(local.source,"Vaani")
  assert.match(local.summary,/0:04 to 0:16/)
  const assisted=overview(input,{run:"Replay {count} consecutive clips from {start} to {end}."})
  assert.equal(assisted.source,"Gemini-assisted")
  assert.match(assisted.summary,/Replay 3 consecutive clips from 0:04 to 0:16/)
  assert.deepEqual(assisted.clips,local.clips)
  assert.deepEqual(assisted.counts,local.counts)
  assert.deepEqual(overview(input,{none:"Replay any clip."}),local)
  assert.deepEqual(overview(input,{run:42}),local)
  assert.equal((await PDFDocument.load(await createReport(assisted))).getPageCount(),1)
})
test("no highlights, separated highlights, and skipped clips use the correct replay cues",()=>{
  const lines={none:"Replay any clip.",single:"Review the highlighted clip at {start}.",
    all:"Begin with the first highlighted clip at {start}.",
    separate:"Listen to the first highlighted clip at {start}."}
  assert.match(overview(sample(8,[0,4]),lines).summary,/Replay any clip/)
  assert.match(overview(sample(8,[0,4],[4]),lines).summary,/Review the highlighted clip at 0:04/)
  assert.match(overview(sample(12,[0,8],[0,8]),lines).summary,/Begin with the first/)
  assert.match(overview(sample(12,[0,4,8],[0,8]),lines).summary,/Listen to the first/)
  assert.equal(overview(sample(6,[2],[2]),lines).source,"Vaani")
})
test("distribution uses actual clip starts, with midpoint starts in the second half",()=>{
  const input=starts=>sample(24,[0,4,8,12,16,20],starts)
  assert.match(overview(input([0,8])).summary,/first half/)
  assert.match(overview(input([12,20])).summary,/second half/)
  const g=overview(input([0,12]),{both:"Highlighted clips begin in both halves."})
  assert.equal(g.source,"Gemini-assisted")
  assert.match(g.summary,/begin in both halves/)
  assert.match(g.summary,/0:00/)
})
