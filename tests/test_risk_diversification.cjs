// Local regression test for the embedded goal optimizer. No dependencies.
 // Run from the repository root: node tests/test_risk_diversification.cjs
const fs=require('fs'), assert=require('assert/strict'), path=require('path');
const template=fs.readFileSync(process.argv[2]||path.join(__dirname,'..','modello.html'),'utf8');
const start=template.indexOf('function goalOptimizerView(context){');
const end=template.indexOf('\nfunction vRischio(){',start);
assert(start>=0&&end>start,'goal optimizer not found');
const moduleText=template.slice(start,end).replace(' return root;\n}', ' root.test={params,search,update,evaluate,riskReasons,orderOK,weightedSeed,metrics,addFrontier,pickFrontier,compare,getState:()=>state,select:v=>{selected=v}};return root;\n}');
const vm=require('vm');
function elem(){return {value:'',options:[],disabled:false,hidden:false,textContent:'',innerHTML:'',isConnected:true,checked:false,attrs:{},parentElement:{textContent:'campo'},addEventListener(){},setAttribute(k,v){this.attrs[k]=v},replaceChildren(...a){this.options=a}}}
function rootEl(){const nodes={},tabs=['target','base','candidate','mixed','manual','outside'].map(v=>Object.assign(elem(),{dataset:{tab:v}}));const root=elem();Object.defineProperty(root,'innerHTML',{set(s){this.markup=s;for(const a of s.matchAll(/<([a-z]+)[^>]*id="go-([^"]+)"[^>]*>/g)){const x=elem();const val=a[0].match(/\bvalue="([^"]+)"/);if(val)x.value=val[1];x.checked=a[0].includes(' checked');if(a[1]==='select'){const src=s.slice(a.index).split('</select>',1)[0];x.options=[...src.matchAll(/<option\s+([^>]*)>/g)].map(o=>({value:o[1].match(/value="([^"]+)"/)?.[1],selected:o[1].includes('selected')}));x.value=x.options.find(o=>o.selected)?.value||x.options[0]?.value||''}nodes[a[2]]=x}},get(){return this.markup}});root.querySelector=s=>nodes[s.replace('#go-','')]||null; root.querySelectorAll=s=>s==='[data-tab]'?tabs:s==='aside input,aside select'?Object.values(nodes):[];root.nodes=nodes;root.tabs=tabs;return root}
const writes=[];const ctx=vm.createContext({el:rootEl,rkStressPP:0,stk:x=>Number(x.stake),riskEligible:x=>x.valid!==false&&x.p>0&&x.p<1&&x.quota>1&&x.stake>0,riskUniqueOpen:a=>new Set(a.map(x=>x.gid)).size===a.length,riskSetting:(k,d)=>d,save:(k,v)=>writes.push([k,v]),document:{createElement:elem},setTimeout:f=>f(),console});
vm.runInContext(moduleText,ctx);
function mount(data={}){ctx.C={budget:20,used:0,rem:20,slots:4,cashKnown:true,cash:72.38,realized:0,open:[],today:[],uncertain:false,...data};return vm.runInContext('goalOptimizerView(C)',ctx)}
let root=mount();
function run(settings={},data=null){if(data)root=mount(data);for(const [k,v] of Object.entries(settings)){if(typeof v==='boolean')root.nodes[k].checked=v;else root.nodes[k].value=String(v)}root.test.select("target");let start=performance.now();root.test.update();return {error:root.nodes.error.textContent,state:root.test.getState(),result:root.nodes.result.innerHTML,time:performance.now()-start,tabs:root.tabs}}
function inspect(x,expectedCount,full,cap){assert.equal(x.error,'');assert(x.state);const {c,r}=x.state;let scenarios=0;for(const k of ['target','candidate','mixed','outside']){const s=r[k];if(!s)continue;scenarios++;if(expectedCount!==null)assert.equal(s.A.length,expectedCount,k);else assert(s.A.length<=c.n,k);if(full!==null)assert.equal(s.total,full,k);else assert(s.total<=c.remaining+1e-8,k);
for(let z of s.A){assert(z.s<=cap+1e-8,k);if(c.balanced)assert(z.s+1e-8>=s.total/(2*s.A.length),k+" balanced");assert(Math.abs(z.s*20-Math.round(z.s*20))<1e-7);assert(Math.abs(z.q*100-Math.round(z.q*100))<1e-7);assert(z.p>=c.min-1e-8);for(let y of s.A)if(c.descending){if(z.p<y.p-1e-8){assert(z.s<y.s-1e-8,k+' strict probability sizing');assert(z.s<=y.s*z.p/y.p+1e-8,k+' proportional probability sizing')}else if(Math.abs(z.p-y.p)<=1e-8&&z.q>y.q+1e-8)assert(z.s<=y.s+1e-8,k+' equal-probability quote ordering')}}
if(k==='outside')assert(s.low.loss>c.lossChance+1e-8||(c.severeChance!==null&&s.low.lossSevere>c.severeChance+1e-8)||s.low.ev<=1e-8||s.low.oneWorst< -c.oneCap-1e-8||s.low.worst< -c.maxLoss-1e-8);
else{assert(s.low.loss<=c.lossChance+1e-8,k);assert(c.severeChance===null||s.low.lossSevere<=c.severeChance+1e-8,k+' severe loss');assert(s.low.ev>0,k);assert(s.low.oneWorst>=-c.oneCap-1e-8,k);assert(s.low.worst>=-c.maxLoss-1e-8,k)}
if(k==='target'||k==='outside')assert(s.low.hit>0,k);
}
if(r.target)assert(r.target.low.hit+1e-8>=r.maxHit-r.tolerance,'target chance tolerance');
if(r.candidate){assert(r.candidate.low.hitReduced>0);assert(r.candidate.low.hitReduced+1e-8>=r.maxReducedHit-Math.min(.03,.1*r.maxReducedHit))}
if(!r.target&&!r.candidate)assert(x.result.includes('Nessun piano compatibile con l’obiettivo'));if(!r.target&&r.candidate)assert(x.result.includes('Alternativa con margine ridotto'));
 console.log(JSON.stringify({scenarios,tested:r.tested,time:Math.round(x.time),target:r.target&&{total:r.target.total,A:r.target.A,hit:r.target.low.hit,loss:r.target.low.loss,tail:r.target.low.tail},outside:r.outside&&{total:r.outside.total,A:r.outside.A,hit:r.outside.low.hit,loss:r.outside.low.loss},candidate:r.candidate&&{total:r.candidate.total,A:r.candidate.A},reason:r.reason}));return r}
let x=run({slots:4,budgetMode:'full'});let r=inspect(x,4,20,6);assert(r.outside||r.target);if(r.outside){root.tabs.find(x=>x.dataset.tab==="outside").onclick();assert(root.nodes.result.innerHTML.includes("NON COMPATIBILE"));} 
x=run({slots:4,budgetMode:'full',maxShare:20});r=inspect(x,4,20,4);assert(!r.target&&!r.outside&&r.reason.includes('Intero residuo incompatibile'));
x=run({slots:4,budgetMode:'residual',maxShare:30});r=inspect(x,4,null,6);assert(r.target||r.outside||r.candidate);
x=run({slots:4,countMode:'max',budgetMode:'residual'});inspect(x,null,null,6);
const open={stake:5,quota:1.4,p:.7,gid:'one'};x=run({slots:3,budgetMode:'full'},{budget:15,used:5,rem:10,slots:3,open:[open],today:[open]});r=inspect(x,3,10,4.5);assert(r.target||r.outside||r.candidate);
x=run({slots:4,budgetMode:'full'},{budget:20.03,rem:20.03});r=inspect(x,4,20,6);assert(r.target||r.outside||r.candidate);
x=run({slots:4,budgetMode:'full'},{cash:12});r=inspect(x,4,20,6);assert(!r.target&&!r.candidate&&!r.outside&&r.reason.includes('incompatibile'));
ctx.rkStressPP=3;
x=run({slots:4,budgetMode:'full'},{budget:20,rem:20});inspect(x,4,20,6);assert.equal(x.state.c.haircut,.03);
ctx.rkStressPP=0;
x=run({slots:4,budgetMode:'residual',goal:50,severeChance:5},{budget:20,rem:20});r=inspect(x,4,null,6);assert(!r.target||r.target.low.lossSevere<=.05+1e-8);
const c=root.test.params(),A=[{s:5.55,q:1.43,p:.714},{s:9.85,q:1.57,p:.7}];const m=root.test.evaluate(c,A);const maths={order:root.test.orderOK(A,c),one:m.low.oneWorst,two:m.low.twoWorst,bruteOne:Math.min(...m.low.d.filter(x=>x.e===1).map(x=>x.v)),bruteTwo:Math.min(...m.low.d.filter(x=>x.e===2).map(x=>x.v)),writes:writes.map(x=>x[0])};assert.equal(maths.order,false);assert.equal(maths.one,maths.bruteOne);assert.equal(maths.two,maths.bruteTwo);assert(maths.writes.every(x=>x.startsWith('go-')));console.log('PASS: structural, risk, UI markup, math, persistence checks',maths.one,maths.two);
// Candidate-selection regression: a tiny chance cannot be selected just because risk is small.
const faux=(hit,lossSevere,lossValue)=>({total:10,low:{hit,hitReduced:hit,lossSevere,lossValue,avgLoss:lossValue,tail:-3,oneWorst:-1,twoWorst:-2,loss:.2,worst:-10}});
let frontier=[];for(const m of [faux(.05,.01,.1),faux(.4,.12,2),faux(.38,.09,1),faux(.3,.03,.5)])root.test.addFrontier(frontier,m,'hit');
const chosen=root.test.pickFrontier(frontier,'hit');assert.equal(chosen.max,.4);assert.equal(chosen.best.low.hit,.38);assert.equal(chosen.best.low.lossSevere,.09);
const calc=root.test.evaluate(c,[{s:5,q:1.4,p:.75},{s:5,q:1.5,p:.7}]).low;
assert(Math.abs(calc.lossSevere-calc.d.filter(x=>x.v< -c.lossBand-1e-8).reduce((a,b)=>a+b.w,0))<1e-8);
assert(Math.abs(calc.lossValue+calc.d.filter(x=>x.v<0).reduce((a,b)=>a+b.v*b.w,0))<1e-8);
console.log('PASS: automatic goal / loss trade-off and severity math');

// Equal stakes at different probabilities must be rejected; equal-p profiles remain eligible.
const unequalRisk=[{s:5,q:1.23,p:.83},{s:5,q:1.57,p:.7}];
assert.equal(root.test.orderOK(unequalRisk,c),false);
assert.equal(root.test.orderOK(unequalRisk,{...c,descending:false}),true);
assert.equal(root.test.orderOK([{s:5,q:1.43,p:.7},{s:5,q:1.57,p:.7}],c),true);
assert.equal(root.test.orderOK([{s:5,q:1.43,p:.7},{s:5.05,q:1.57,p:.7}],c),false);
let profiles=[{q:1.23,p:.83},{q:1.26,p:.81},{q:1.52,p:.7},{q:1.57,p:.7}];
let weighted=root.test.weightedSeed(profiles,400,120,c);
assert(weighted);assert.equal(weighted.reduce((sum,x)=>sum+Math.round(x.s*20),0),400);
assert(root.test.orderOK(weighted,c));assert(new Set(weighted.map(x=>x.s)).size>1);
assert(weighted.every(x=>x.s<=6&&Math.abs(x.s*20-Math.round(x.s*20))<1e-8));
assert.equal(root.test.weightedSeed(profiles,400,100,c),null);
console.log('PASS: probability-weighted five-cent allocation; equal stakes on different probabilities rejected');
console.log('WEIGHTED SEED',JSON.stringify(weighted));

ctx.rkStressPP=5;
x=run({slots:4,budgetMode:'residual',goal:40},{budget:15,rem:15,slots:4});r=inspect(x,4,null,4.5);
assert.equal(x.state.c.haircut,.05);
if(r.target||r.candidate)assert(root.test.orderOK((r.target||r.candidate).A,x.state.c));
console.log('PASS: default 5-point stress scenario');
