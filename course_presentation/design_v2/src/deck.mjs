import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const OUT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
const ROOT=path.resolve(OUT,"../..");
const WORK=path.join(OUT,".work");
const require=createRequire(import.meta.url);
const modules=process.env.RUNTIME_NODE_MODULES;
const dist=modules ? path.join(modules,"@oai/artifact-tool/dist/artifact_tool.mjs") : require.resolve("@oai/artifact-tool");
const {Presentation,PresentationFile}=await import(pathToFileURL(dist));
const notePath="teaching_materials/SPEAKER_NOTES.md";
const factPath="teaching_materials/FACT_SHEET.md";
const chapters=new Map();
for(const part of (await fs.readFile(path.join(ROOT,notePath),"utf8")).split(/^## /m).slice(1)) {
  const [heading,...body]=part.replaceAll("\r\n","\n").split("\n");
  chapters.set(Number(heading.slice(0,2)),body.join("\n").trim().split(/\n\s*\n/));
}
if(chapters.size!==14) throw Error("Expected 14 approved chapters");

const W=1280,H=720,X=84,RIGHT=1196;
const WHITE="#FFFFFF",INK="#192626",TEAL="#116D60",PURPLE="#604285",RED="#A8422C",
  REAL="#637578",LINE="#BAC8C6",FAINT="#E0EBE8",WASH="#EFF6F4";
const SUN="https://cs.uwaterloo.ca/~jorchard/academic/SunOrchard_NECO2020.pdf";
const GAN="https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf";
const FA="presentation_assets/";
const CIF=FA+"appendix/cifar_replay/";
const PAPER="paper_reproduction/";
const DESIGN={
  A:{label:"Noto",title:"Noto Sans SC Medium",body:"Noto Sans SC",bold:false,contrast:false},
  B:{label:"DengXian",title:"DengXian",body:"DengXian",bold:true,contrast:true},
};
const digits=Array.from({length:10},(_,i)=>i);
const names=["Plane","Car","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"];
const noLine={style:"solid",fill:"none",width:0};
const assets=new Map();
const times=[0,20,32,38,36,36,44,40,75,42,39,36,54,55,44,43,42,44];
const isPilot=process.argv.includes("--pilot");
let deck, design;

function pos(left,top,width,height) {
  if(left<0 || top<0 || left+width>W+.001 || top+height>H+.001) throw Error("Outside slide: "+[left,top,width,height]);
  return {left,top,width,height};
}

function txt(s,value,x,y,w,h,{size=25,role="body",color=INK,align="left",name,weight}={}) {
  const title=role==="title" || role==="heading";
  const font=role==="en" ? "Inter" : title ? design.title : design.body;
  const shape=s.shapes.add({name:name??value,geometry:"textbox",position:pos(x,y,w,h),fill:"none",line:noLine});
  shape.text=value;
  shape.text.style={typeface:font,fontSize:size+"pt",color,bold:weight??(title&&design.bold),
    alignment:align,verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
  return shape;
}
const heading=(s,value,x,y,w,opts={})=>txt(s,value,x,y,w,47,{size:26,color:TEAL,role:"heading",...opts});

function shape(s,geometry,x,y,w,h,fill,stroke="none",width=0,name="Diagram") {
  return s.shapes.add({name,geometry,position:pos(x,y,w,h),fill,line:{style:"solid",fill:stroke,width}});
}
const rule=(s,x,y,w,color=LINE)=>shape(s,"rect",x,y,w,1.25,color);
const dot=(s,x,y,r=5,fill=INK,border="none",width=0)=>shape(s,"ellipse",x-r,y-r,2*r,2*r,fill,border,width);

function poly(s,pts,{color=INK,width=2.1,name="Connection"}={}) {
  const x=Math.min(...pts.map(p=>p[0]))-1,y=Math.min(...pts.map(p=>p[1]))-1;
  const w=Math.max(...pts.map(p=>p[0]))-x+1,h=Math.max(...pts.map(p=>p[1]))-y+1;
  const xy=pts.map(([a,b])=>({x:a-x,y:b-y}));
  return s.shapes.add({name,geometry:"custom",position:pos(x,y,w,h),line:{style:"solid",fill:color,width},
    fill:"none",customPaths:[{width:w,height:h,commands:[{moveTo:xy[0]},...xy.slice(1).map(p=>({lineTo:p}))]}]});
}

function pointArrow(s,[x1,y1],[x2,y2],color,stroke=2.1) {
  const dx=x2-x1,dy=y2-y1,L=Math.hypot(dx,dy);
  const u=dx/L,v=dy/L;
  poly(s,[[x2-10*u-5*v,y2-10*v+5*u],[x2,y2],[x2-10*u+5*v,y2-10*v-5*u]],
    {color,width:stroke,name:"Arrowhead"});
}

function arrow(s,pts,{color=INK,width=2.1,both=false,name="Prediction arrow"}={}) {
  poly(s,pts,{color,width,name});
  pointArrow(s,pts.at(-2),pts.at(-1),color,width);
  if(both) pointArrow(s,pts[1],pts[0],color,width);
}

function page(title,notes=[],sources=[]) {
  const s=deck.slides.add();
  s.background.fill=WHITE;
  if(title) txt(s,title,X,48,RIGHT-X,67,{size:37,role:"title",name:"Title"});
  const prep=times[deck.slides.items.length-1];
  const paras=(!isPilot && prep ? ["主讲建议 "+prep+" 秒",...notes] : notes).map(run=>({runs:[{run}]}));
  if(sources.length) {
    paras.push({runs:[]},{runs:[{run:"资料来源",style:{bold:true}}]});
    for(const run of sources) paras.push({runs:[{run}]});
  }
  if(paras.length) s.speakerNotes.text=paras;
  return s;
}

async function picture(s,filename,x,y,w,h,alt=filename,anchor="center") {
  if(!assets.has(filename)) assets.set(filename,await fs.readFile(path.join(WORK,"assets",filename+".png")));
  const blob=assets.get(filename);
  if(blob.toString("ascii",12,16)!=="IHDR") throw Error("Malformed PNG "+filename);
  const iw=blob.readUInt32BE(16),ih=blob.readUInt32BE(20),r=Math.min(w/iw,h/ih);
  s.images.add({blob,contentType:"image/png",alt,fit:"contain",
    position:pos(x+(anchor==="center"?(w-iw*r)/2:0),y+(h-ih*r)/2,iw*r,ih*r)});
}
const formula=(s,key,x,y,w,h,alt)=>picture(s,key,x,y,w,h,alt,"left");

function legend(s, entries, x,y) {
  for(const {glyph,label,color,w} of entries) {
    if(glyph==="●") dot(s,x+12,y+21,5.5,color);
    else if(glyph==="○") dot(s,x+12,y+21,5.3,WHITE,color,1.75);
    else if(glyph==="★") shape(s,"star5",x+3,y+12,18,18,color,"none",0,label+" legend");
    else if(glyph==="━") poly(s,[[x+3,y+21],[x+23,y+21]],{color,width:2.65,name:label+" legend"});
    else if(glyph==="×") {
      poly(s,[[x+6,y+15],[x+18,y+27]],{color,width:2.25,name:label+" legend"});
      poly(s,[[x+18,y+15],[x+6,y+27]],{color,width:2.25,name:label+" legend"});
    } else txt(s,glyph,x,y,25,42,{size:21,color,align:"center"});
    txt(s,label,x+31,y,w-31,42,{size:20});
    x+=w;
  }
}
const key=(glyph,label,color,w)=>({glyph,label,color,w});

async function imageTable(s,rows,ids,{x=255,y=208,side=91,dx=108,dy=106,labelX=X,labelWidth=155,
    columns=ids.map(i=>names[i]),columnSize=20,labels=true}={}) {
  for(const [i,heading] of columns.entries()) {
    txt(s,String(heading),x+i*dx-8,y-47,side+16,36,{size:columnSize,role:"en",align:"center"});
  }
  for(const [i,[label,asset]] of rows.entries()) {
    if(labels) txt(s,label,labelX,y+i*dy,labelWidth,side,{size:21});
    for(const [j,k] of ids.entries())
      await picture(s,asset+"/"+k,x+j*dx,y+i*dy,side,side,label+"，"+columns[j]);
  }
}

function bodyLines(s,lines,x,y,w,{size=25,step=48,color=INK}={}) {
  for(const [i,line] of lines.entries()) txt(s,line,x,y+step*i,w,42,{size,color});
}

async function cover() {
  const s=page(null,["课程展示封面。组员与日期按课上要求填写。"],[factPath]);
  if(isPilot && design.contrast) {
    txt(s,"预测编码网络的分类与生成",X,232,1112,100,{size:49,role:"title",name:"Title"});
    txt(s,"CIFAR-10 实验与 Sun、Ganjidoost 方法复现",X+3,363,1105,59,{size:27});
    txt(s,"神经科学导论",X+3,151,600,48,{size:23,color:TEAL});
  } else {
    txt(s,"神经科学导论",X+5,159,610,50,{size:24,color:TEAL});
    txt(s,"预测编码网络的",X,226,1090,89,{size:55,role:"title",name:"Title"});
    txt(s,"分类与生成",X,311,1060,99,{size:55,role:"title"});
    txt(s,"CIFAR-10 实验与 Sun、Ganjidoost 方法复现",X+4,463,1090,59,{size:27});
  }
}

async function predictionError() {
  const s=page("预测编码的误差与活动",[...chapters.get(2).slice(0,2)],
    [factPath,"repo/pcn_cifar10.py",FA+"00_overview/Fig01_task.png"]);
  const ys=isPilot&&design.contrast ? 247 : 224;
  const nodes=[{cx:265,label:"前一层活动",notation:"previous_activity"},
               {cx:900,label:"第 i 层的活动",notation:"current_activity"}];
  for(const {cx,label,notation} of nodes){
    txt(s,label,cx-133,ys-66,266,50,{size:24,align:"center"});
    await picture(s,notation,cx-57,ys,114,53,label+"的符号");
    rule(s,cx-66,ys+63,132,TEAL);
  }
  arrow(s,[[423,ys+32],[756,ys+32]],{color:INK});
  txt(s,"预测值",440,ys-33,137,47,{size:23,align:"right"});
  await picture(s,"prediction_value",589,ys-30,128,42,"前一层对第 i 层的预测");
  await formula(s,"residual",112,ys+136,504,87,"误差等于当前活动减去前一层对它的预测");
  await formula(s,"energy_only",666,ys+136,476,96,"能量等于各层残差平方之和的一半");
  txt(s,"预测为 1，当前为 2，误差为 1",112,ys+252,503,49,{size:23});
  txt(s,"推断时调整活动，使总误差降低",666,ys+252,534,49,{size:23});
}

async function genCompare() {
  const s=page("生成式 PCN 的 CIFAR-10 输出",[chapters.get(4)[0],
    "看同一列：真实测试图与类别对应的两种生成结果。判别式末图仍是明显噪声。生成式网络由类别直接预测像素，输出更平滑，物体的边缘和细节仍难辨认。最后一行是同类训练图像的像素平均。接下来用简化模型解释平方误差为什么偏向这样的输出。",
    "两套网络分别训练。投影页固定展示飞机、汽车、猫、狗、船五类，来自 Fig04 既有顺序中的第 1、2、4、5、7 列，未据可辨认程度挑选。备用页保留完整比较。"],
    [CIF+"manifest.json",FA+"02_classmate_generative/Fig04_cifar_comparison.png"]);
  heading(s,"类别 → 隐藏活动 → 像素",X,126,810,{size:24});
  const ids=[0,1,3,5,8];
  await imageTable(s,[["真实样本","real"],["判别式反推","noise_end"],["生成式输出","top_down"],["类别平均图","mean"]],ids,
    isPilot&&design.contrast?{x:294,y:232,side:90,dx:170,dy:98,labelWidth:190}:
      {x:260,y:227,side:102,dx:178,dy:112,labelWidth:165});
}

async function decays() {
  const s=page("活动衰减与权重衰减",chapters.get(6),[SUN+"#page=13",factPath]);
  const chartY=isPilot&&design.contrast?287:238;
  const chartH=isPilot&&design.contrast?365:407;
  heading(s,"活动衰减：在给定映射下选解",X,129,540,{size:24});
  heading(s,"权重衰减：训练时改变映射",658,129,536,{size:24});
  const fy=isPilot&&design.contrast?212:177;
  await formula(s,"map_start",90,fy,505,64,"A 等于 (1,0)，标签固定为 1 时解的横坐标固定");
  await formula(s,"map_after",658,fy,538,64,"最小连接权重为 (1/5,2/5)，解所在直线随之改变");
  await picture(s,"geom_activity",79,chartY,535,chartH,"候选解在竖线上，最短解 (1,0) 与训练点 (1,2) 相距两个单位");
  await picture(s,"geom_joint",645,chartY,552,chartH,"改变映射以后，新的垂线与候选解直线交于训练点 (1,2)");
  legend(s,[key("★","训练点",INK,133),key("○","候选解",TEAL,133),key("●","最短解",PURPLE,132)],
    isPilot?443:783,isPilot?640:61);
  if(!isPilot) txt(s,"精确拟合示意",562,61,187,42,{size:20});
}

const modelCenters=[203,459,715,970];
function network(s,y,{branch=false,loop=false,type=null}={}) {
  const labels=["图像","隐藏层 1","隐藏层 2","类别"];
  if(type) txt(s,type,87,y-72,166,46,{size:24,role:"en",color:TEAL});
  for(const [i,cx] of modelCenters.entries()) {
    txt(s,labels[i],cx-87,y-37,174,45,{size:24,align:"center"});
    dot(s,cx,y+20,5,i===0?TEAL:INK);
  }
  const linkY=y+20;
  for(let i=0;i<3;i++) arrow(s,[[modelCenters[i]+11,linkY],[modelCenters[i+1]-11,linkY]],
    {name:"Classification prediction",width:1.8});
  if(!branch) return;
  const ny=linkY+102;
  arrow(s,[[modelCenters[0],linkY+13],[modelCenters[0],ny-12]],{color:TEAL,both:true,width:2.15});
  arrow(s,[[modelCenters[0]+11,ny],[modelCenters[1]-11,ny]],{color:TEAL,both:true,width:2.15});
  dot(s,modelCenters[0],ny,5.5,TEAL);
  dot(s,modelCenters[1],ny,7,TEAL);
  txt(s,"自编码隐藏层",modelCenters[0]-99,ny+17,198,44,{size:22,align:"center",color:TEAL});
  txt(s,"潜活动 z",modelCenters[1]-90,ny+17,180,44,{size:23,align:"center",color:TEAL});
  if(loop){
    const x=modelCenters[1];
    arrow(s,[[x+9,ny-2],[x+49,ny-31],[x+77,ny-28],[x+88,ny-9],
      [x+77,ny+12],[x+45,ny+17],[x+10,ny+3]],{color:TEAL,width:2.35,name:"Hopfield latent recurrence"});
    txt(s,"Hopfield 循环预测",x+100,ny-22,315,49,{size:22,color:TEAL});
  }
}

async function typeII() {
  const s=page("Type II：输入端的自编码支路",chapters.get(10),
    [GAN+"#page=3",factPath,PAPER+"probability_baselines/mnist_pcn.py"]);
  const y1=isPilot&&design.contrast?202:194, y2=isPilot&&design.contrast?369:345;
  network(s,y1,{type:"Type I"});
  network(s,y2,{type:"Type II",branch:true});
  const introX=659, introY=isPilot&&design.contrast?470:434;
  heading(s,"自编码器",introX,introY,515,{size:25});
  bodyLines(s,["压缩图像，再用潜活动重建图像。","本地生成时，固定类别和潜活动。"],
    introX,introY+56,540,{size:23,step:46});
}

async function typeCompare() {
  const s=page("多模态生成的合成数据实验",[...chapters.get(12),
    "图中是 20 维数据的二维投影。命中按原空间的目标簇半径判定。Type I 和 Type II 各 12 模拟秒，Type III 为 60 模拟秒。"],
    [FA+"05_ganjidoost/Fig09_type_models.png",PAPER+"type3_followup/diagnosis/metrics_staged_2500.json"]);
  const legends=[key("●","训练样本",REAL,154),key("×","命中目标簇",TEAL,177),key("×","未命中",RED,134)];
  legend(s,legends,85,119);
  const cols=[["Type I","固定类别","0/61"],["Type II","固定类别和潜活动","61/61"],
    ["Type III","固定类别，随机或零初态","12/61"]];
  const first=77,step=373;
  for(const [i,[name,condition,count]] of cols.entries()){
    const x=first+i*step;
    if(!isPilot) {
      txt(s,name,x+88,181,160,50,{size:26,role:"en",color:TEAL});
      txt(s,count,x+247,181,92,50,{size:25,role:"en",align:"right",weight:true});
      txt(s,condition,x+56,232,330,45,{size:21,align:"center"});
    } else {
      txt(s,name,x,181,370,48,{size:27,role:"en",color:TEAL,align:"center"});
      txt(s,condition,x,229,370,42,{size:22,align:"center"});
      if(design.contrast) txt(s,count,x,280,370,46,{size:24,role:"en",align:"center",weight:true});
    }
    await picture(s,"triad_"+i,x,(isPilot&&design.contrast)?335:283,370,isPilot?322:365,
      name+" 的各生成端点叠加于同一标签的两个训练模式");
    if(isPilot&&!design.contrast) txt(s,count,x,606,370,51,{size:25,role:"en",align:"center",weight:true});
  }
}

async function background() {
  const s=page("图像分类与类别生成",chapters.get(1),
    [FA+"01_classmate_discriminative/Fig02_cifar_discriminative.png",notePath]);
  heading(s,"分类",X,163,454,{size:30});
  heading(s,"生成",671,163,431,{size:30});
  await picture(s,"real/3",X,243,218,218,"CIFAR-10 测试集猫图");
  arrow(s,[[335,352],[445,352]]);
  txt(s,"猫",472,313,105,78,{size:39,role:"heading",align:"center"});
  txt(s,"猫",687,313,105,78,{size:39,role:"heading",align:"center"});
  arrow(s,[[828,352],[938,352]]);
  shape(s,"rect",978,243,218,218,WASH,LINE,1.5,"Unknown generated image");
  txt(s,"待生成图像",978,309,218,83,{size:25,align:"center"});
}

function states(s,y,labels,selected) {
  const loc=[387,681,980];
  for(const [index,label] of labels.entries()){
    const cx=loc[index], active=index===selected;
    if(active) shape(s,"rect",cx-111,y,222,73,WASH,FAINT,1.4,label+"（固定）");
    txt(s,label,cx-111,y,222,71,{size:24,align:"center",color:active?TEAL:INK});
  }
  arrow(s,[[508,y+36],[559,y+36]]);
  arrow(s,[[806,y+36],[861,y+36]]);
}

async function clamping() {
  const s=page("分类与反向推断固定的变量",[chapters.get(2).at(-1),
    "箭头在两行都向右，表示训练好的预测函数。反向推断是在同一目标下调整自由活动。"],[factPath,notePath]);
  heading(s,"分类",87,178,275,{size:28});
  txt(s,"固定输入",90,228,247,45,{size:23});
  states(s,183,["给定图像","计算隐藏活动","预测类别"],0);
  heading(s,"反向推断",87,331,276,{size:28});
  txt(s,"固定类别",90,381,247,45,{size:23});
  states(s,336,["更新输入像素","更新隐藏活动","指定类别"],2);
  rule(s,86,502,1108,LINE);
  bodyLines(s,["训练：固定图像与正确类别，先调整隐藏活动，再更新权重。",
    "训练完成后：分类和反向推断都保持权重固定。"],86,525,1108,{size:24,step:47});
}

async function discriminative() {
  const s=page("CIFAR-10 判别式 PCN 的反推",chapters.get(3),[
    CIF+"manifest.json",FA+"01_classmate_discriminative/Fig02_cifar_discriminative.png",
    FA+"01_classmate_discriminative/Fig03_cifar_energy_score.png","repo/pcn_cifar10.py"]);
  const ids=[0,1,2,3,5,6,8,9];
  await imageTable(s,[["噪声初态","noise_start"],["1000 步末图","noise_end"]],ids,
    {x:241,y:197,side:103,dx:121,dy:121,labelWidth:157});
  rule(s,X,462,1112);
  txt(s,"真实测试图像",85,476,477,48,{size:24,role:"heading",color:TEAL});
  txt(s,"生成图重新输入原分类器",644,476,552,48,{size:24,role:"heading",color:TEAL});
  txt(s,"分类准确率 81.03%",85,526,477,51,{size:26});
  txt(s,"9/10 命中指定类别，末图仍以噪点为主",644,526,552,57,{size:23});
}

async function meanModel() {
  const s=page("平方误差与类别均值",[...chapters.get(4).slice(1),
    "这里的 a 是总为这个类别输出的同一张图。第一项只由训练数据决定，第二项在 a 等于平均图时为零。右侧是逐像素平均的算术示意，黑白边缘位置有差异时，同一坐标可能平均成灰。"],
    [factPath,"teaching_materials/KNOWLEDGE_GUIDE.md §2.3"]);
  txt(s,"简化模型：用同一张预测图 a 拟合该类样本 xⱼ，N 为样本数。",X,132,1112,51,{size:24});
  await formula(s,"mean_loss_simple",X,220,700,78,"平均像素平方误差");
  await formula(s,"mean_expand_simple",X,335,700,88,"把损失分解为类内离散度和偏离类别均值的平方距离");
  await formula(s,"mean_estimator",X,486,697,91,"最优预测 a 等于同类图像逐像素平均");
  txt(s,"第二项在 a 取类别平均图时为零。",X,598,711,47,{size:23});
  const kx=825;
  heading(s,"单像素平均示意",kx,225,371,{size:23});
  for(const [i,color] of ["#101716","#FFFFFF","#808080"].entries()){
    shape(s,"rect",kx+123*i,304,71,71,color,INK,1.2,"Single pixel schematic");
  }
  txt(s,"+",899,308,41,60,{size:28,role:"en",align:"center"});
  txt(s,"→",1022,308,44,60,{size:27,align:"center"});
  bodyLines(s,["同一位置在不同样本里","可能是黑色或白色，","平均后呈灰色。"],kx,403,375,{size:23,step:43});
}

async function inverse() {
  const s=page("Sun：线性分类网络的逆问题",chapters.get(5),[SUN+"#page=13",factPath]);
  await formula(s,"inverse",X,195,595,85,"固定输出时，加入任意落在映射零空间中的向量不改变输出");
  bodyLines(s,["A 是学到的线性映射。","x 是输入，y 是给定的类别输出。","Az = 0 表示 z 的变化不影响输出。"],
    X,324,613,{size:24,step:62});
  await formula(s,"map_start",689,151,504,67,"A 为 (1,0) 时，固定 y 为 1 得到一条竖直直线");
  legend(s,[key("★","训练点",INK,138),key("○","其他可行解",TEAL,177)],762,208);
  await picture(s,"geom_solutions",686,259,509,385,"固定 y=1 时，x₁=1 上有无穷多点可行");
}

async function sunLinear() {
  const s=page("Sun 的线性实验复现",[...chapters.get(7),
    "图显示种子 2500、三维数据在原型方向和正交方向上的投影。平均原型距离按原三维空间计算，数值汇总三个种子。四组为本地受控复现。"],
    [FA+"03_sun/Fig06_sun_decay.png",PAPER+"sun_ganjidoost_followup/run_02/metrics.json",SUN+"#page=16"]);
  legend(s,[key("★","训练原型",INK,151),key("○","初态",REAL,111),key("×","反推终点",TEAL,145)],X,123);
  txt(s,"横轴为原型方向，纵轴为训练空间的正交方向",522,122,674,44,{size:20,align:"right"});
  const settings=[["无衰减","0.855"],["仅权重衰减","0.792"],["仅活动衰减","0.483"],["联合衰减","0.057"]];
  for(const [i,[label,metric]] of settings.entries()){
    const x=X+559*(i%2),y=177+241*Math.floor(i/2);
    heading(s,label,x+38,y,358,{size:23,color:i===3?TEAL:INK});
    txt(s,"距离 "+metric,x+374,y,147,45,{size:23,align:"right",color:i===3?TEAL:INK});
    await picture(s,"sun_panel_"+i,x+17,y+43,522,198,label+"：训练原型、配对起点与反推终点");
  }
}

async function sunMNIST() {
  const s=page("Sun 的 MNIST 实验复现",[...chapters.get(8),
    "相似度是与同类平均图的余弦。论文是 1000 张训练图的浅层 Tanh 模型。图阵列来自本地种子 610 每类第一轨迹，统一像素尺度。数字取三个种子平均。训练日程与积分设置有别于论文。"],
    [FA+"03_sun/Fig07_sun_mnist.png",PAPER+"outputs/sun_mnist/metrics.csv",SUN+"#page=21"]);
  const rows=[["无衰减","sun_mnist_0"],["仅活动衰减","sun_mnist_1"],
    ["仅权重衰减","sun_mnist_2"],["联合衰减","sun_mnist_3"]];
  txt(s,"与同类平均图的余弦相似度",X,116,1100,45,{size:24});
  await imageTable(s,rows,digits,{x:230,y:221,side:71,dx:82,dy:82,labelWidth:146,columns:digits});
  txt(s,"本地相似度",1050,170,146,40,{size:20,align:"center",color:TEAL});
  for(const [i,v] of ["0.343","0.341","0.722","0.502"].entries()) {
    txt(s,v,1054,221+i*82,138,71,{size:24,role:"en",align:"center"});
  }
  rule(s,X,556,1110);
  txt(s,"原论文（训练设置不同）",X,577,495,49,{size:22,role:"heading",color:TEAL});
  txt(s,"无衰减 0.0098　联合衰减 0.4274",555,576,642,51,{size:24});
}

async function modes() {
  const s=page("单峰与双峰的生成对照",chapters.get(9),[
    FA+"04_multimodal_problem/Fig08_single_vs_two_modes.png",
    PAPER+"sun_ganjidoost_followup/run_02/paired_modes_arrays.npz",factPath]);
  legend(s,[key("●","同类训练样本",REAL,218),key("×","反推终点",TEAL,160)],X,124);
  txt(s,"两组的前向分类准确率均为 100%",522,124,674,43,{size:24,align:"right",role:"heading",color:TEAL});
  heading(s,"单峰：终点位于数据簇内",132,194,511,{size:24,color:INK,align:"center"});
  heading(s,"双峰：终点位于两个簇之间",667,194,525,{size:24,color:INK,align:"center"});
  await picture(s,"single_at_mean",X,244,550,387,"单峰条件中的训练样本与恢复点");
  await picture(s,"two_balanced_modes",647,244,550,387,"双峰条件中的训练样本与位于两个簇间的恢复点");
}

async function typeIII() {
  const s=page("Type III：潜层加入 Hopfield 循环",chapters.get(11),
    [GAN+"#page=4",factPath,PAPER+"probability_baselines/mnist_pcn.py"]);
  network(s,222,{type:"Type III",branch:true,loop:true});
  heading(s,"固定类别",X,468,512,{size:26});
  heading(s,"潜活动如何稳定",656,468,540,{size:26});
  bodyLines(s,["图像和潜活动在推断中共同调整。"],X,527,520,{size:23});
  bodyLines(s,["稍受扰动后仍能回到的状态，","称为局部稳定点。","潜层循环可形成多个稳定点。"],656,518,540,{size:23,step:41});
}

async function access() {
  const s=page("Type III 的稳定点与访问困难",[...chapters.get(13),
    "两组使用同一标签、同一权重、同样的 60 模拟秒预算。右组先用整张真实样本确定活动和误差的起点，正式反推时释放该图像；48/48 命中。左组 12/61 命中，已在上一页标出。星号由局部稳定性检查验证。"],
    [FA+"06_our_extensions/Fig11_type3_access.png",PAPER+"type3_followup/diagnosis/metrics_staged_2500.json"]);
  const marks=[key("●","训练样本",REAL,160),key("★","已验证稳定点",INK,218),
    key("○","轨迹起点",INK,170),key("×","命中",TEAL,114),key("×","未命中",RED,134)];
  legend(s,marks,X,125);
  heading(s,"随机或零初态",123,190,510,{size:25,align:"center",color:INK});
  heading(s,"真样本预推断后释放",673,190,506,{size:25,align:"center",color:INK});
  txt(s,"部分轨迹进入簇外",123,237,510,42,{size:23,align:"center"});
  txt(s,"48/48 命中目标簇",673,237,506,42,{size:23,align:"center"});
  await picture(s,"access_0",X,279,546,356,"随机和零初态有的进入正确簇，有的进入簇外");
  await picture(s,"access_1",650,279,546,356,"用真实样本初始化内部活动再释放，终点均在正确簇内");
}

async function mnist() {
  const s=page("Type III 的 MNIST 同初态比较",[chapters.get(14)[0],
    "图阵列按每类固定的第二个起点选取，数值来自预先选定的配对批次，目标类别由独立分类器判定。第一行是真实图像的聚类中心。更长推断提高了本批类别命中，图中仍能看到难辨认的结果。"],
    [FA+"05_ganjidoost/Fig10_mnist_fidelity.png",PAPER+"probability_baselines/mnist_summary/long_610.npz",GAN+"#page=10"]);
  await imageTable(s,[["真图聚类中心","gan_mnist_0"],["Type III  30 s","gan_mnist_3"],
    ["Type III  90 s","gan_mnist_4"]],digits,
    {x:263,y:204,side:83,dx:93,dy:98,labelWidth:172,columns:digits});
  rule(s,X,514,1111);
  txt(s,"独立分类器的目标类别命中率",X,536,568,51,{size:24,color:TEAL,role:"heading"});
  txt(s,"30 s　45.3%",679,537,230,56,{size:25,align:"center"});
  arrow(s,[[920,564],[961,564]],{color:TEAL,width:2});
  txt(s,"90 s　68.0%",974,537,223,56,{size:25,align:"center"});
}

async function summary() {
  const s=page("分类与生成的实验结论",chapters.get(14).slice(1),[factPath,SUN,GAN]);
  const facts=[
    ["CIFAR-10 原始实验","判别式反推仍是噪点，生成式输出平滑但模糊。"],
    ["Sun 的两种衰减","活动衰减选最短解，权重衰减改变可行解；特定线性条件下可恢复原型。"],
    ["Ganjidoost Type II / III","自编码器保留形态，潜层循环允许多个稳定模式。"],
    ["自主多模式生成","只给类别时，Type III 难以可靠生成多种真实形态。"],
  ];
  for(const [i,[name,detail]] of facts.entries()){
    const y=166+i*111;
    txt(s,name,X,y,359,60,{size:24,role:"heading",color:TEAL});
    const lines=i===1?["活动衰减选最短解，权重衰减改变可行解。","特定线性条件下可恢复原型。"]:[detail];
    if(lines.length===1) txt(s,detail,466,y,730,60,{size:23});
    else bodyLines(s,lines,466,y-8,730,{size:23,step:37});
  }
}

async function references() {
  const s=page("参考文献",["报告使用本项目原始代码、终审事实表及以下两篇论文。"],[SUN,GAN,factPath]);
  heading(s,"Sun & Orchard (2020)",X,166,1110,{size:26,role:"en"});
  bodyLines(s,["A Predictive-Coding Network That Is Both Discriminative and Generative",
    "Neural Computation　DOI 10.1162/neco_a_01311"],X,220,1112,{size:22,step:45});
  heading(s,"Ganjidoost & Orchard (2025)",X,370,1110,{size:26,role:"en"});
  bodyLines(s,["Enhancing Predictive Coding Networks for Multi-Modal Generation and Classification",
    "DOI 10.21428/594757db.e2edb565"],X,424,1112,{size:20,step:47});
}

async function trajectories() {
  const s=page("判别式 PCN 的推断轨迹",[
    "备用页。记录同一批噪声初态的几个时间点。PC 能量来自固定类别的网络状态。目标概率来自把每一步图像重新输入原模型，使用前向输出的 softmax。猫和鹿的最终图命中目标，狗没有命中。"],
    [FA+"01_classmate_discriminative/Fig03_cifar_energy_score.png",CIF+"discriminative_noise.npz"]);
  const steps=[0,30,100,300,1000],cats=[3,4,5];
  for(const [j,k] of steps.entries())
    txt(s,String(k),188+j*105,176,79,43,{size:20,role:"en",align:"center"});
  for(const [i,c] of cats.entries()){
    const y=231+i*119;
    txt(s,names[c],X,y,100,79,{size:22,role:"en"});
    for(const [j,k] of steps.entries()) await picture(s,"noise_"+k+"/"+c,188+j*105,y,79,79,
      names[c]+" 在第 "+k+" 步的图像");
  }
  legend(s,[key("━","Cat",TEAL,107),key("━","Deer",PURPLE,119),key("━","Dog",RED,111)],780,144);
  await picture(s,"all_trace",732,197,466,455,"能量及重新前向分类时的目标类别概率");
}

async function fullCifar() {
  const s=page("CIFAR-10 十类完整对照",["备用页。依次比较真实样本、从噪声反推的判别式模型、从标签直接计算的生成式模型、逐像素训练类均值。统一显示尺度。"],
    [FA+"02_classmate_generative/Fig04_cifar_comparison.png",CIF+"manifest.json"]);
  await imageTable(s,[["真实样本","real"],["判别式反推","noise_end"],["生成式输出","top_down"],
    ["类别平均图","mean"]],digits,{x:242,y:204,side:85,dx:96,dy:105,labelWidth:155});
}

async function generativeTrajectory() {
  const s=page("生成式 PCN 的直接生成与迭代",["备用页。前五列为同一模型从噪声初态继续推断的轨迹，最后一列为逐层计算得到的零残差输出。第 300 步仍与直接生成不同。"],
    [FA+"02_classmate_generative/Fig05_cifar_generative_trajectory.png",CIF+"generative.npz"]);
  const steps=[0,15,60,100,300,"直接生成"];
  for(const [j,k] of steps.entries())
    txt(s,String(k),222+j*154,145,114,45,{size:20,role:typeof k==="number"?"en":"body",align:"center"});
  for(const [i,c] of [0,1,5,6].entries()){
    const y=199+i*107;
    txt(s,names[c],X,y,115,89,{size:22,role:"en"});
    for(const [j,k] of steps.entries()) await picture(s,(typeof k==="number"?"gen_"+k:"top_down")+"/"+c,
      233+j*154,y,92,92,names[c]+" "+k);
  }
}

async function theorem() {
  const s=page("Sun 的最小范数反解",[...chapters.get(6),
    "设训练列 X、Y 均满列秩，在精确拟合下最小 Frobenius 范数映射为 A*=YX†。X† 在 col X 上可逆地恢复坐标，Y 满列秩，因此核只包含 col X 的正交补。任一精确解均为训练点 x_i 加上此核中的 z；两向量正交，因此最短解是 x_i。线性对称反馈的有限活动衰减允许残差，λ→0⁺时得到伪逆。"],
    [SUN+"#page=13","teaching_materials/QA.md §A1–A2",factPath]);
  heading(s,"活动衰减：给定 A，选择最短逆解",X,147,1112,{size:25});
  await formula(s,"ridge",X,198,940,76,"线性岭解在衰减趋零时达到最小范数伪逆解");
  heading(s,"权重衰减：在精确拟合下选择最小范数映射",X,318,1112,{size:25});
  await formula(s,"theorem",X,374,800,70,"最小范数矩阵及其零空间");
  await formula(s,"norms",X,468,835,70,"训练点与零空间向量正交，训练点是最短逆解");
  txt(s,"X、Y 分别收集训练输入与输出列，两者均须满列秩。",X,573,1112,49,{size:24});
}

async function mnistExtra() {
  const s=page("MNIST 的潜活动条件对照",[
    "备用页。全部统计使用完整的 30 模拟秒批次。Type II 的图像行来自持续固定潜活动；表另外列初态写入后释放以及无潜先验。独立分类器评价。此处 Type III 的 43.8% 来自完整批次，主讲的配对 45.3% 取自预先固定的子集。"],
    [FA+"05_ganjidoost/Fig10_mnist_fidelity.png",PAPER+"probability_baselines/REPORT.md",
    PAPER+"probability_baselines/mnist_type2_latent.py"]);
  await imageTable(s,[["Type I  30 s","gan_mnist_1"],["Type II  30 s","gan_mnist_2"],
    ["Type III  30 s","gan_mnist_3"]],digits,
    {x:248,y:187,side:74,dx:95,dy:82,labelWidth:160,columns:digits});
  heading(s,"30 秒目标类别命中率",X,455,1112,{size:23});
  const stats=[["Type I","25.0%"],["Type II 固定","50.0%"],["Type II 仅初始化","48.0%"],
    ["Type II 无潜值","48.3%"],["Type III","43.8%"]];
  for(const [i,[label,num]] of stats.entries()){
    const x=X+i*222;
    txt(s,label,x,522,222,45,{size:20,align:"center"});
    txt(s,num,x,569,222,55,{size:25,role:"en",align:"center"});
  }
}

async function pilot() {
  const pages=[cover,predictionError,genCompare,decays,typeII,typeCompare];
  for(const test of Object.values(DESIGN)){
    design=test;
    for(const make of pages) await make();
  }
}

deck=Presentation.create({slideSize:{width:W,height:H}});
if(isPilot) await pilot();
else {
  design=DESIGN.B;
  for(const make of [cover,background,predictionError,clamping,discriminative,genCompare,
    meanModel,inverse,decays,sunLinear,sunMNIST,modes,typeII,typeIII,typeCompare,access,
    mnist,summary,references,trajectories,fullCifar,generativeTrajectory,theorem,mnistExtra]) await make();
}
const target=path.join(WORK,isPilot?"pilot.pptx":"generated_baseline.pptx");
await fs.mkdir(WORK,{recursive:true});
await (await PresentationFile.exportPptx(deck)).save(target);
const inspected=target+".inspect.ndjson";
try {await fs.rename(inspected,path.join(WORK, (isPilot?"pilot":"full")+".inspect.ndjson"));}
catch(error) {if(error.code!=="ENOENT") throw error;}
