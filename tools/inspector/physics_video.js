// Encode a fixed timeline through the existing inspector after simulation exits.
const {chromium}=require("playwright");
const fs=require("node:fs"), path=require("node:path"), os=require("node:os");
const {pathToFileURL}=require("node:url"), {execFileSync}=require("node:child_process");
(async()=>{
  const [pageFile,output,view="drive"]=process.argv.slice(2);
  if(!["drive","field"].includes(view))throw Error("Expected drive or field");
  const frames=fs.mkdtempSync(path.join(os.tmpdir(),"inspector-frames-"));
  const browser=await chromium.launch();
  try {
    const page=await browser.newPage({viewport:{width:1024,height:576}});
    const errors=[];page.on("pageerror",e=>errors.push(e));
    await page.goto(pathToFileURL(path.resolve(pageFile)).href+"#t=0&view="+view);
    const end=await page.evaluate(()=>window.__inspector.S.header.clock_samples.at(-1)[1]);
    for(let i=0;i<Math.ceil(end*30);i++){
      await page.evaluate(t=>window.__inspector.frameAtPhysics(t),i/30);
      await page.screenshot({type:"jpeg",quality:88,path:path.join(frames,String(i).padStart(5,"0")+".jpg")});
    }
    if(errors.length)throw errors[0];
    execFileSync("ffmpeg",["-loglevel","error","-n","-framerate","30","-i",frames+"/%05d.jpg","-c:v","libvpx-vp9","-threads","2","-deadline","realtime","-cpu-used","6","-pix_fmt","yuv420p",output]);
  } finally {await browser.close();fs.rmSync(frames,{recursive:true,force:true});}
})().catch(e=>{console.error(e);process.exitCode=1;});
