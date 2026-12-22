import test from "node:test"
import assert from "node:assert/strict"
import { overview, range } from "../frontend/overview.ts"
import { createReport } from "../frontend/report.ts"
import { createRequire } from "node:module"
const { PDFDocument } = createRequire(new URL("../frontend/package.json",import.meta.url))("pdf-lib")

const sample=(duration,starts,positive=[],threshold=.5)=>({
  duration_sec:duration,threshold,
  window_scores:starts.map(start=>({start_sec:start,end_sec:start+4,
    prediction:positive.includes(start)?"SLD":"below_threshold"}))
})

test("overlapping and touching highlights merge without swallowing an unscored gap",()=>{
  const data=sample(25,[0,2,4,6,10,16,18,20],[2,4,6,10,16])
  const original=structuredClone(data)
  const g=overview(data)
  assert.deepEqual(g.highlights.map(range),["0:02 - 0:14","0:16 - 0:20"])
  assert.deepEqual(g.spans.map(s=>s.kind),["clear","review","unscored","review","clear","unscored"])
  assert.equal(g.spans.reduce((s,v)=>s+v.end-v.start,0),25)
  assert.deepEqual(data,original)
  assert.match(g.notes[0],/quiet/)
})
test("an unflagged interval separates highlights, even when all audio was analyzed",()=>{
  const g=overview(sample(12,[0,2,4,6,8],[0,6]))
  assert.deepEqual(g.spans.map(s=>[s.kind,s.start,s.end]),[
    ["review",0,4],["clear",4,6],["review",6,10],["clear",10,12]])
  assert.equal(g.notes.length,0)
})
test("no highlights, full coverage and non-default sensitivity are explained",()=>{
  const times=Array.from({length:29},(_,i)=>i*2)
  const none=overview(sample(60,times))
  assert.equal(none.headline,"No sections highlighted")
  assert.match(none.summary,/parts it checked/)
  const all=overview(sample(60,times,times,.1))
  assert.deepEqual(all.highlights.map(range),["0:00 - 1:00"])
  assert.match(all.headline,/One section/)
  assert.match(all.notes[0],/custom/)
  assert.equal(all.tips.length,3)
})
test("the personal PDF opens and fits a full minute on one page",async()=>{
  for(const duration of [4,60,300]){
    const positive=Array.from({length:Math.floor(duration/6)},(_,i)=>6*i)
    const model=overview(sample(duration,duration===4?[0]:positive,positive,.4))
    const bytes=await createReport(model)
    const pdf=await PDFDocument.load(bytes)
    assert.equal(pdf.getTitle(),"Vaani | Your speech overview")
    if(duration<=60)assert.equal(pdf.getPageCount(),1)
    else assert.ok(pdf.getPageCount()>=2)
  }
})
