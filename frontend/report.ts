import { PDFDocument, StandardFonts, rgb } from "pdf-lib"
import { caution, labels, range, time, type Overview } from "./overview.ts"

// Only the listening guide enters the PDF. Audio, file names and scores stay out.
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
  text("Your speech overview",left,83,26,true)
  text("Recording length   "+time(guide.duration),left,121,12,false,muted)
  box(left,156,content,115,tint)
  text(guide.headline,left+17,172,18,true,teal)
  paragraph(guide.summary,202,left+17,content-34)
  text("Listening timeline",left,294,15,true)
  for(const span of guide.spans){
    box(left+content*span.start/guide.duration,326,content*(span.end-span.start)/guide.duration,19,colors[span.kind])
  }
  text("0:00",left,351,10,false,muted)
  text(time(guide.duration),width-left-regular.widthOfTextAtSize(time(guide.duration),10),351,10,false,muted)
  const kinds=["review","clear","unscored"] as const
  kinds.forEach((kind,i)=>{
    const x=left+i*162
    box(x,382,10,10,colors[kind])
    text(labels[kind],x+16,379,11,true)
  })
  let y=402
  for(const note of guide.notes)y=paragraph(note,y,left,content,11)+3
  if(guide.highlights.length){
    text("Times to revisit",left,y,13,true)
    y+=20
    guide.highlights.forEach((span,i)=>{
      if(i%4===0 && y>740){page=pdf.addPage([width,height]);frame();text("Times to revisit",left,83,16,true);y=113}
      text(range(span),left+(i%4)*126,y,12,true,teal)
      if(i%4===3 || i===guide.highlights.length-1)y+=17
    })
  }
  if(y>512){page=pdf.addPage([width,height]);frame();y=74}
  y+=16
  text("What you can do next",left,y,16,true)
  y+=32
  guide.tips.forEach((tip,i)=>{
    text(String(i+1),left,y,12,true,teal)
    y=paragraph(tip,y,left+22,content-22)+10
  })
  box(left,693,content,74,ink)
  text("Keep in mind",left+15,703,12,true,white)
  const note=caution.split(". ")
  note.forEach((line,i)=>text(line+(i===0?".":""),left+15,724+i*15,11,false,white))
  return pdf.save()
}
