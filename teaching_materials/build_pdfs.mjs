import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";
import { spawnSync } from "node:child_process";

const DIR=path.dirname(fileURLToPath(import.meta.url));
const ROOT=path.dirname(DIR);
const WORK=path.join(DIR,".work");
const require=createRequire(import.meta.url);
const pkg=process.env.RUNTIME_NODE_MODULES;
const {marked}=await import(pkg ? pathToFileURL(path.join(pkg,"marked/lib/marked.esm.js")) : "marked");
const {chromium}=require(pkg ? path.join(pkg,"playwright") : "playwright");
const browserPath=process.env.PCN_BROWSER ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const repository="https://github.com/happyzi518518/predictive-coding/blob/analysis/pc-mechanism/";
const docs=["FACT_SHEET","KNOWLEDGE_GUIDE","PPT_CONTENT","QA","SPEAKER_NOTES"];
const only=process.argv.find(arg=>arg.startsWith("--only="))?.slice(7);
if(only && !docs.includes(only)) throw Error("Unknown teaching document: "+only);
const selection=only?[only]:docs;
const esc=str=>String(str).replaceAll("&","&amp;").replaceAll('"',"&quot;")
  .replaceAll("<","&lt;").replaceAll(">","&gt;");

const css=String.raw`
@page { size: A4; margin: 15mm 15mm 17mm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei", "Noto Sans SC", sans-serif; color: #1d2629;
       font-size: 10.5pt; line-height: 1.56; margin: 0; }
h1,h2,h3,h4 { font-weight: 650; color: #183a38; break-after: avoid; line-height: 1.34; }
h1 { font-size: 23pt; margin: 0 0 13pt; letter-spacing: 0.02em; }
h2 { font-size: 16pt; margin: 16pt 0 5pt; }
h3 { font-size: 12.75pt; margin: 12pt 0 4pt; }
h4 { font-size: 11pt; margin: 9pt 0 3pt; }
p { margin: 0 0 6pt; orphans: 2; widows: 2; }
li { margin: 0 0 4pt; }
ul,ol { margin: 4pt 0 9pt; padding-left: 18pt; }
li p:last-child { margin-bottom: 0; }
a { color: #1b625e; text-decoration: none; overflow-wrap: anywhere; }
code { font-family: Consolas, monospace; font-size: 0.90em; color: #253e44; overflow-wrap:anywhere; }
pre { white-space: pre-wrap; }
blockquote { margin: 5pt 0; padding: 1pt 9pt; border-left: 2px solid #87a9a2; }
hr { border: none; border-top: 1px solid #cad9d7; margin: 12pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; line-height: 1.42;
        table-layout: auto; margin: 7pt 0 12pt; overflow-wrap: anywhere; }
thead { display: table-header-group; }
th,td { border: 1px solid #d0ddda; padding: 5pt 6pt; text-align: left; vertical-align: top; }
th { color: #153c38; background: #edf4f1; font-weight: 650; }
tr { break-inside: avoid; }
img { max-width: 100%; }
.math-inline { display: inline-block; object-fit: contain; }
.math-display { display: block; margin: 7pt auto 9pt; break-inside: avoid; object-fit: contain; }
`;

function toHtml(doc, data) {
  let html=marked.parse(data.markdown,{gfm:true});
  html=html.replace(/<p>PCNMATH(\d+)TOKEN<\/p>/g,(_,i)=>math(i,true))
           .replace(/PCNMATH(\d+)TOKEN/g,(_,i)=>math(i,false));
  html=html.replace(/(<a\b[^>]* href=")([^"]+)(")/g,(full,start,href,end)=>{
    if(/^(https?:|mailto:|#)/i.test(href)) return full;
    const [raw,fragment]=href.split("#",2);
    const resolved=path.resolve(DIR,decodeURIComponent(raw));
    const relative=path.relative(ROOT,resolved);
    if(relative.startsWith("..")) throw Error("Link outside repository in "+doc+": "+href);
    const url=repository+relative.split(path.sep).map(encodeURIComponent).join("/");
    return start+url+(fragment ? "#"+fragment : "")+end;
  });
  return "<!doctype html><html lang=\"zh-Hans\"><head><meta charset=\"utf-8\"><title>"+
    esc(doc)+"</title><style>"+css+"</style></head><body>"+html+"</body></html>";

  function math(i, block) {
    const m=data.formulas[Number(i)];
    const svg=Buffer.from(m.svg).toString("base64");
    const inline=block ? "" : ";vertical-align:-"+m.depth+"em";
    const s="width:"+m.w+"em;height:"+m.h+"em"+inline;
    return '<img class="math-'+(block?"display":"inline")+'" style="'+s+
      '" aria-label="'+esc(m.tex)+'" src="data:image/svg+xml;base64,'+svg+'">';
  }
}

await fs.mkdir(WORK,{recursive:true});
for(const doc of selection) {
  const scratch=path.join(WORK,doc+".json");
  const child=spawnSync(process.env.PYTHON ?? "python",
    [path.join(DIR,"build_math.py"),path.join(DIR,doc+".md"),scratch],{stdio:"inherit"});
  if(child.status!==0) throw Error("Formula compilation failed for "+doc);
  const data=JSON.parse(await fs.readFile(scratch,"utf8"));
  await fs.writeFile(path.join(WORK,doc+".html"),toHtml(doc,data));
  console.log(doc+": "+data.formulas.length+" formula occurrences");
}

if(!process.argv.includes("--html-only")) {
  const browser=await chromium.launch({executablePath:browserPath,headless:true});
  try {
    const page=await browser.newPage({locale:"zh-CN"});
    for(const doc of selection) {
      await page.setContent(await fs.readFile(path.join(WORK,doc+".html"),"utf8"),{waitUntil:"load"});
      const images=await page.locator("img").evaluateAll(imgs=>imgs.every(img=>img.complete && img.naturalWidth>0));
      if(!images) throw Error("An image failed to render in "+doc);
      await page.pdf({path:path.join(DIR,doc+".pdf"),preferCSSPageSize:true,printBackground:true,
        displayHeaderFooter:true,headerTemplate:"<span></span>",
        footerTemplate:'<div style="width:100%;padding-right:15mm;text-align:right;font:8.5pt Arial;color:#4a5d60"><span class="pageNumber"></span></div>'});
    }
  } finally { await browser.close(); }
}
