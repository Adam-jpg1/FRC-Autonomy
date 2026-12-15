// Frame-step the existing inspector (single run or physics comparison).
// Usage: node collection_video.js replay.html video.mp4 [drive|field]
const {chromium} = require("playwright");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {spawn} = require("node:child_process");
const {once} = require("node:events");

(async () => {
  const [file, output, view="drive"] = process.argv.slice(2);
  if (fs.existsSync(output)) throw Error("Output exists");
  const browser = await chromium.launch();
  let encoder;
  try {
    const page = await browser.newPage({viewport:{width:1280,height:720}});
    const errors = [];
    page.on("pageerror", e=>errors.push(e));
    await page.goto(pathToFileURL(path.resolve(file)).href);
    const paired = await page.evaluate(()=>!!window.__compare);
    const panes = paired ? await Promise.all(["L","R"].map(async id=>
      (await page.locator("#"+id).elementHandle()).contentFrame())) : [page.mainFrame()];
    const spans = [];
    for (const frame of panes) {
      await frame.waitForFunction(()=>window.__inspector?.S?.header?.clock_samples?.length);
      spans.push(await frame.evaluate(view=>{
        const {S}=window.__inspector;
        S.layers.clocks=true;
        S.view=view;
        return S.header.clock_samples.at(-1)[1];
      },view));
    }
    const end=Math.min(...spans);
    const frames=Math.ceil(end*30-1e-8);
    if(!(frames>0)) throw Error("No common physics time");
    if (paired && view==="field") await page.click("#vf");
    encoder=spawn("ffmpeg",["-loglevel","error","-n","-f","image2pipe","-framerate","30",
      "-vcodec","mjpeg","-i","-","-c:v","libx264","-preset","veryfast","-crf","24",
      "-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",output],{stdio:["pipe","ignore","inherit"]});
    const done=once(encoder,"exit");
    for(let i=0;i<frames;i++){
      if(paired) await page.evaluate(t=>{
        document.querySelector("#scrub").value=t;
        document.querySelector("#clock").textContent="Physics "+t.toFixed(2)+" s · 1×";
      },i/30);
      await Promise.all(panes.map(frame=>frame.evaluate(t=>window.__inspector.frameAtPhysics(t),i/30)));
      if(errors.length) throw errors[0];
      const frame=await page.screenshot({type:"jpeg",quality:87});
      if(!encoder.stdin.write(frame)) await once(encoder.stdin,"drain");
    }
    encoder.stdin.end();
    if((await done)[0]!==0) throw Error("Video encoding failed");
    console.log(JSON.stringify({file,output,view,spans,frames,seconds:frames/30}));
  } finally {
    if (encoder?.exitCode===null) encoder.kill();
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
