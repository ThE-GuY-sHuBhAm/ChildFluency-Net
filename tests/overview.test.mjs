import test from "node:test"
import assert from "node:assert/strict"
import { overview, range, clipLabel, barHeight, listeningList, overlaps } from "../frontend/overview.ts"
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
  assert.deepEqual(g.clips.map(clipLabel),["Possible stuttering","Possible stuttering","Check audio","Check audio","No clear signs","Too short"])
  assert.deepEqual(g.clips.map(s=>s.score),[.8,.8,null,null,.2,null])
  assert.deepEqual(g.clips.map(barHeight),[80,80,10,10,20,10])
  assert.deepEqual(g.counts,{review:2,clear:1,uncertain:0,unscored:3})
  assert.match(g.headline,/2 of 3/)
  assert.deepEqual(g.sections.map(range),["0:00 - 0:08"])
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
  assert.match(offsetOnly.headline,/No complete/)
  assert.equal(offsetOnly.counts.clear,0)
})
test("one minute gives 15 clips from 29 research windows at any threshold",()=>{
  const times=Array.from({length:29},(_,i)=>i*2)
  const none=overview(sample(60,times))
  assert.equal(none.counts.clear,15)
  assert.match(none.summary,/15 four-second clips/)
  const all=overview(sample(60,times,times,.1))
  assert.equal(all.highlights.length,15)
  assert.equal(range(all.clips.at(-1)),"0:56 - 1:00")
  assert.match(all.headline,/15 of 15/)
  assert.match(all.notes[0],/custom/)
})
test("a single clip and a shorter ending remain independently playable",()=>{
  const one=overview(sample(4,[0],[0]))
  assert.equal(one.clips.length,1)
  assert.match(one.headline,/only clip/)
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
    assert.equal(pdf.getCreator(),"Vaani Web v1.1")
    if(duration<=60)assert.equal(pdf.getPageCount(),1)
    else assert.ok(pdf.getPageCount()>=2)
  }
})

test("the exact new report goes into the guide without changing the actual clips",async()=>{
  const input=sample(22,[0,4,8,12,16],[4,8,12])
  const local=overview(input)
  assert.deepEqual(local.sections.map(range),["0:04 - 0:16"])
  assert.match(local.summary,/0:04 to 0:16/)
  const report="Possible signs of stuttering appeared in 3 of 5 four-second clips. These clips were together from 0:04 to 0:16."
  const assisted=overview(input,report)
  assert.equal(assisted.headline,local.headline)
  assert.equal(assisted.headline+" "+assisted.summary,report)
  assert.ok(assisted.generated)
  assert.deepEqual(overview(input,"Listen from 0:04. What do you hear?"),local)
  assert.deepEqual(assisted.clips,local.clips)
  assert.deepEqual(assisted.counts,local.counts)
  assert.deepEqual(overview(input,null),local)
  assert.equal((await PDFDocument.load(await createReport(assisted))).getPageCount(),1)
})
test("58 seconds with nine marked clips gives three replay sections and an unchecked ending",()=>{
  const data=sample(58,Array.from({length:28},(_,i)=>i*2),[0,4,8,24,28,32,44,48,52])
  const g=overview(data)
  assert.deepEqual(g.sections.map(range),["0:00 - 0:12","0:24 - 0:36","0:44 - 0:56"])
  assert.match(g.headline,/9 of 14/)
  assert.match(g.summary,/0:00 to 0:12, 0:24 to 0:36 and 0:44 to 0:56/)
  assert.doesNotMatch(g.summary,/\?|listen|review/i)
  assert.equal(clipLabel(g.clips.at(-1)),"Too short")
  assert.deepEqual(g.counts,{review:9,clear:5,uncertain:0,unscored:1})
})
test("summary describes isolated and consecutive clips in order",()=>{
  const g=overview(sample(24,[0,4,8,12,16,20],[0,8,12,16]))
  assert.match(g.summary,/0:00 to 0:04 and 0:08 to 0:20/)
  assert.deepEqual(g.sections.map(range),["0:00 - 0:04","0:08 - 0:20"])
  assert.deepEqual(overview(sample(12,[0,8],[0,8])).sections.map(range),["0:00 - 0:04","0:08 - 0:12"])
})

test("the highlight filter keeps original clip numbers, boundaries and report data",()=>{
  const guide=overview(sample(22,[0,4,8,16],[4,16]))
  const original=structuredClone(guide)
  assert.deepEqual(listeningList(guide.clips,true).map(({number,clip})=>[number,clip.start,clip.end]),
    [[2,4,8],[5,16,20]])
  assert.deepEqual(listeningList(guide.clips,false).map(r=>r.clip),guide.clips)
  assert.deepEqual(guide,original)
  assert.deepEqual(listeningList(overview(sample(8,[0,4])).clips,true),[])
})

test("guarded decisions drive both reports, without filling gaps or counting overlaps as events",async()=>{
  const data=sample(18,[0,2,4,8,12],[0,2,8],.775)
  data.guarded=true
  data.window_scores[0].sld_prob=.57
  data.window_scores[2].prediction="uncertain"
  const report="Possible signs of stuttering appeared in 2 of 4 four-second clips. They fell from 0:00 to 0:04 and 0:08 to 0:12."
  for(const g of [overview(data),overview(data,report)]){
    assert.deepEqual(g.counts,{review:2,uncertain:1,clear:1,unscored:1})
    assert.match(g.explanation,/1 of 4 checked clips was uncertain/)
    assert.deepEqual(g.sections.map(range),["0:00 - 0:04","0:08 - 0:12"])
    assert.equal((await PDFDocument.load(await createReport(g))).getPageCount(),1)
  }
  assert.deepEqual(overlaps(data),[{start:2,end:4}])
  const all=sample(4,[0])
  all.window_scores[0].prediction="uncertain"
  assert.match(overview(all).headline,/unsure/)
  assert.equal(overview(all,report).generated,false)
})
