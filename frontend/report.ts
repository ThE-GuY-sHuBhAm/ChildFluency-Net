import { PDFDocument, StandardFonts, rgb } from "pdf-lib"
import { barHeight, caution, clipLabel, kinds, labels, range, time, type Overview } from "./overview.ts"

// Only the listening guide enters the PDF. Audio, file names and numeric scores stay out.
export async function createReport(guide:Overview) {
  const pdf=await PDFDocument.create()
  pdf.setTitle("Vaani | Your speech overview")
  pdf.setAuthor("Vaani")
  const regular=await pdf.embedFont(StandardFonts.Helvetica)
  const bold=await pdf.embedFont(StandardFonts.HelveticaBold)
  const ink=rgb(.07,.19,.24), muted=rgb(.27,.37,.43), teal=rgb(.02,.42,.38)
  const tint=rgb(.92,.97,.96), white=rgb(1,1,1)
  const colors={review:rgb(.91,.59,.16),clear:rgb(.13,.62,.55),unscored:rgb(.76,.8,.82)}
  const width=595, height=842, left=44, content=width-2*left
  let page=pdf.addPage([width,height])
  function box(x:number,top:number,w:number,h:number,color=teal){
    page.drawRectangle({x,y:height-top-h,width:w,height:h,color})
  }
  function text(value:string,x:number,top:number,size=12,strong=false,color=ink){
    page.drawText(value,{x,y:height-top-size,size,font:strong?bold:regular,color})
  }
  function paragraph(value:string,top:number,x=left,max=content,size=12){
    let line=""
    for(const word of value.split(" ")){
      const next=line?line+" "+word:word
      if(regular.widthOfTextAtSize(next,size)>max){
        text(line,x,top,size,false,muted)
        top+=size+5
        line=word
      }else line=next
    }
    text(line,x,top,size,false,muted)
    return top+size+5
  }
  function frame(){
    box(0,0,width,6)
    ;[9,18,28,18,9].forEach((h,i)=>box(left+i*6,44-h/2,3.5,h))
    text("Vaani",left+37,30,21,true,teal)
    text("PERSONAL REPORT",width-145,38,10,true,muted)
    box(left,783,content,1,colors.unscored)
    text("Vaani   /   Research use only",left,797,10,true,muted)
    text("Page "+pdf.getPageCount(),width-85,797,10,false,muted)
  }
  frame()
  text("Summary",left,73,22,true)
  text("Recording length   "+time(guide.duration),width-left-135,83,11,false,muted)
  const sectionTimes=guide.sections.map(s=>time(s.start)+"-"+time(s.end))
  const titleSize=Math.min(13.5,(content-34)/bold.widthOfTextAtSize(guide.headline,1))
  box(left,111,content,150,tint)
  text(guide.headline,left+15,122,titleSize,true,teal)
  let top=paragraph(guide.summary,148,left+15,content-32,11)
  if(sectionTimes.length){
    const times=sectionTimes.length<=8?sectionTimes.join("    "):"See the clips marked Listen again below."
    top=paragraph("Listen again    "+times,top+4,left+15,content-32,10)
  }
  if(guide.explanation)paragraph(guide.explanation,top+5,left+15,content-32,10)
  text("Speech over time",left,275,15,true)
  text("Bar height shows the model score. It does not measure severity.",left,297,11,false,muted)
  const step=content/guide.clips.length
  const barWidth=Math.min(45,step*.84)
  guide.clips.forEach((clip,i)=>{
    const h=barHeight(clip)*.52
    box(left+(i+.5)*step-barWidth/2,369-h,barWidth,h,colors[clip.kind])
    if(step>=17)text(String(i+1),left+(i+.5)*step-5,373,9,false,muted)
  })
  kinds.forEach((kind,i)=>{
    const x=left+i*168
    box(x,404,10,10,colors[kind])
    text(labels[kind]+"  "+guide.counts[kind],x+16,400,11,true)
  })
  let y=428
  for(const note of guide.notes)y=paragraph(note,y,left,content,10)+1
  function clipHeading(){
    text("All clips",left,y,14,true)
    y+=26
  }
  clipHeading()
  guide.clips.forEach((clip,i)=>{
    if(i%2===0 && y>663){
      page=pdf.addPage([width,height])
      frame()
      y=82
      clipHeading()
    }
    const x=left+(i%2)*258
    box(x,y+3,8,8,colors[clip.kind])
    text(String(i+1),x+14,y,10,true,muted)
    text(range(clip),x+38,y,10,true)
    text(clipLabel(clip),x+144,y,10,false,muted)
    if(i%2===1)y+=20
  })
  box(left,697,content,70,ink)
  text("Keep in mind",left+15,707,12,true,white)
  const note=caution.split(". ")
  note.forEach((line,i)=>text(line+(i===0?".":""),left+15,728+i*15,11,false,white))
  return pdf.save()
}
