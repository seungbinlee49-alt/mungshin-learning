'use strict';
const $=id=>document.getElementById(id);
const models={logistic:'Logistic regression',linear_svm:'Linear SVM',rbf_svm:'RBF-SVM',rank_svm:'RankSVM'};
const names={full:'All features',without_hog:'Without HOG',without_global_lbp:'Without global LBP',without_hsv:'Without HSV',without_eye_lbp:'Without eye LBP'};
const colors={top1:'#285440',top3:'#a3b68a'};
let data=null,evaluation=1;
const pct=x=>(x*100).toFixed(2);
function text(x,y,label,cls='',anchor='start'){return `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${label}</text>`;}
function compactCharts(){return typeof window.matchMedia==='function'&&window.matchMedia('(max-width: 600px)').matches;}
function svg(content,height,label,width=680){return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}"><title>${label}</title>${content}</svg>`;}
function barChart(rows,dual=true){
 const compact=compactCharts(),canvas=compact?360:680,left=compact?145:175,right=compact?305:611,width=right-left,max=compact?80:70,rowH=dual?66:46,height=rows.length*rowH+63;
 let s='';for(let v=0;v<=max;v+=compact?20:10){const x=left+v/max*width;s+=`<line class="grid-line" x1="${x}" x2="${x}" y1="8" y2="${height-30}"/>`+text(x,height-10,`${v}%`,'','middle');}
 rows.forEach((r,i)=>{const y=22+i*rowH;s+=text(left-16,y+11,r.label,'bar-label','end');for(const [j,key] of (dual?['top1','top3']:['top3']).entries()){const yy=y+j*20,value=r[key]*100;s+=`<rect x="${left}" y="${yy-4}" width="${value/max*width}" height="13" rx="2" fill="${dual?colors[key]:(i===0?colors.top1:colors.top3)}"><title>${r.label} ${key==='top1'?'Top-1':'Top-3'} ${value.toFixed(2)}%</title></rect>`+text(left+value/max*width+7,yy+7,value.toFixed(2),'value-label');}});
 return svg(s,height,dual?`Classifier comparison, ${evaluation===1?'single-photo':'three-photo mean'} evaluation`:'Single-photo feature ablation, Top-3',canvas);
}
function learningChart(rows,label='Top-1 and Top-3 with 40, 80, 120, and 160 training pairs'){
 const compact=compactCharts(),canvas=compact?360:680,l=compact?42:55,r=compact?285:560,t=24,b=compact?230:248,rightEdge=compact?325:r+55;let s='';const x=i=>l+i*(r-l)/(rows.length-1),y=v=>b-v/70*(b-t);
 for(let v=0;v<=70;v+=10){s+=`<line class="grid-line" x1="${l}" x2="${rightEdge}" y1="${y(v)}" y2="${y(v)}"/>`+text(l-12,y(v)+4,`${v}%`,'','end');}
 for(const [v,label] of [[10,'Random Top-1'],[30,'Random Top-3']]){s+=`<line class="baseline" x1="${l}" x2="${rightEdge}" y1="${y(v)}" y2="${y(v)}"/>`+(compact?'':text(l+8,y(v)-7,label,'baseline-label'));}
 for(const key of ['top1','top3']){s+=`<polyline points="${rows.map((row,i)=>`${x(i)},${y(row[key]*100)}`).join(' ')}" fill="none" stroke="${colors[key]}" stroke-width="2.5"/>`;rows.forEach((row,i)=>{const value=row[key]*100;s+=`<circle cx="${x(i)}" cy="${y(value)}" r="4.5" fill="${colors[key]}"><title>${row.actual_train_size} pairs ${key} ${value.toFixed(2)}%</title></circle>`+text(x(i)+(i===0?8:0),y(value)-(compact?18:12),value.toFixed(2),'value-label',i===0?'start':'middle');});s+=text(r+13,y(rows[rows.length-1][key]*100)+5,key==='top1'?'Top-1':'Top-3','series-label');}
 rows.forEach((row,i)=>{s+=text(x(i),b+25,`${row.actual_train_size} pairs`,'','middle');});s+=text((l+r)/2,b+51,'Training relationships','','middle');if(compact)s+=text(canvas/2,b+80,'Dashed: random Top-1 10% / Top-3 30%','baseline-label','middle');return svg(s,b+(compact?95:62),label,canvas);
}
function renderHoldout(){
 const curve=data.holdout.curve.map(r=>({actual_train_size:r.training_pairs,top1:r.top1_mean,top3:r.top3_mean}));
 const full=curve.find(r=>r.actual_train_size===300);
 $('holdoutTop1').innerHTML=pct(full.top1)+'<span>%</span>';$('holdoutTop3').innerHTML=pct(full.top3)+'<span>%</span>';
 $('holdoutLearningRows').innerHTML=curve.map(r=>`<tr class="${r.actual_train_size===300?'selected-row':''}"><td>${r.actual_train_size} pairs</td><td>${pct(r.top1)}</td><td>${pct(r.top3)}</td></tr>`).join('');
 $('holdoutLearningChart').innerHTML=learningChart(curve,'Final 50-pair evaluation: 100, 200, and 300 training relationships');
}
function render(){
 const rows=data.comparison.filter(r=>r.eval_photos===evaluation);
 const modelRows=Object.keys(models).map(model=>({...rows.find(r=>r.model===model&&r.actual_train_size===160&&r.train_photos===3),label:models[model]}));
 const photos=[1,2,3].map(k=>rows.find(r=>r.model==='logistic'&&r.actual_train_size===160&&r.train_photos===k));
 const curve=[40,80,120,160].map(n=>rows.find(r=>r.model==='logistic'&&r.actual_train_size===n&&r.train_photos===3));
 const headline=modelRows[0];$('headlineTop1').innerHTML=pct(headline.top1)+'<span>%</span>';$('headlineTop3').innerHTML=pct(headline.top3)+'<span>%</span>';
 $('evalExplanation').textContent=evaluation===1?'Each score uses one human photo and one photo per dog. Metrics are averaged across three fixed photo routes.':'At evaluation, three photo feature vectors are averaged per subject. This uses more input information than single-photo evaluation.';
 $('modelRows').innerHTML=modelRows.map(r=>`<tr class="${r.model==='logistic'?'selected-row':''}"><td>${r.label}</td><td>${pct(r.top1)}</td><td>${pct(r.top3)}</td></tr>`).join('');
 $('photoRows').innerHTML=photos.map(r=>`<tr><td>${r.train_photos} photo${r.train_photos===1?'':'s'}</td><td>${pct(r.top1)}</td><td>${pct(r.top3)}</td></tr>`).join('');
 $('learningRows').innerHTML=curve.map(r=>`<tr><td>${r.actual_train_size} pairs</td><td>${pct(r.top1)}</td><td>${pct(r.top3)}</td></tr>`).join('');
 $('modelChart').innerHTML=barChart(modelRows);$('learningChart').innerHTML=learningChart(curve);
 document.querySelectorAll('[data-eval]').forEach(b=>{const on=Number(b.dataset.eval)===evaluation;b.classList.toggle('active',on);b.setAttribute('aria-pressed',String(on));});
}
document.querySelectorAll('[data-eval]').forEach(b=>b.addEventListener('click',()=>{if(!data)return;evaluation=Number(b.dataset.eval);render();}));
function renderAll(){render();renderHoldout();$('ablationChart').innerHTML=barChart(data.ablation.map(r=>({...r,label:names[r.name]})),false);}
async function init(){try{const response=await fetch('data/results.json');if(!response.ok)throw Error('data');data=await response.json();renderAll();}catch{document.querySelectorAll('[data-eval]').forEach(b=>b.disabled=true);$('evalExplanation').textContent='Charts could not be loaded. The tables remain available; download the CSV files for all results.';}}
if(typeof window.addEventListener==='function')window.addEventListener('resize',()=>{if(data)renderAll();});
const links=[...document.querySelectorAll('.toc a')];
if('IntersectionObserver' in window){const observer=new IntersectionObserver(entries=>{for(const entry of entries){if(!entry.isIntersecting)continue;links.forEach(a=>a.classList.toggle('current',a.hash==='#'+entry.target.id));}},{rootMargin:'-10% 0px -65% 0px'});document.querySelectorAll('article>section').forEach(s=>observer.observe(s));}
init();
