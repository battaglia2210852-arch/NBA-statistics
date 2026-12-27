// Esegue lo script della pagina senza browser e stampa tutte le previsioni come JSON
const fs=require("fs"),vm=require("vm");
const html=fs.readFileSync(process.argv[2],"utf8");
const sc=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(t=>t.includes("const D="));
if(!sc){console.error("script non trovato");process.exit(2)}
let code=sc.replace(/\ndraw\(\);\s*$/,"\n");
const noop=new Proxy(function(){},{get:(t,k)=>k===Symbol.toPrimitive?()=>"":noop,apply:()=>noop,construct:()=>noop,set:()=>true});
const sb={document:noop,window:noop,history:noop,location:{hostname:"",reload(){}},navigator:noop,localStorage:{getItem:()=>null,setItem(){}},scrollTo(){},scrollY:0,addEventListener(){},setInterval:()=>0,setTimeout:()=>0,console,Date,Math,JSON,TextEncoder,TextDecoder,crypto:require("crypto").webcrypto,btoa,atob};
sb.globalThis=sb;vm.createContext(sb);
code+=`
globalThis.__snap=()=>{const out={giorno:D.giorno,agg:D.agg,QS,games:[],players:[],cons:[]};
 for(const [a,h,t] of D.games){const r=squadre(a,h),Ia=D.info[a]&&D.info[a].st,Ih=D.info[h]&&D.info[h].st;
  const exact=typeof periodEstimate==="function",hasShares=typeof QSg==="function";
  const pe=exact?periodEstimate(a,h,r):{qp:(hasShares?QSg(a,h):QS).map(q=>q*r.t),sd1:12.5,model:"scaled_full_v1"};
  const qp=pe.qp,mu=qp[0]+qp[1];
  const h1rows=typeof periodoQuote==="function"?periodoQuote(a+" @ "+h,"h1"):[];
  const h1=h1rows.map(x=>{const z=typeof periodReference==="function"?periodReference(h1rows,x.l,mu,pe.sd1,"h1"):null;return {b:x.b,l:x.l,o:x.o,u:x.u,fetched_at:x.fetched_at,source_updated_at:x.source_updated_at,p:typeof periodOver==="function"?periodOver(x.l,mu,pe.sd1):1-fi((x.l-mu)/pe.sd1),market_p:z?.market,ref_p:z?.p,weight:z?.weight}});
  out.games.push({a,h,t,...(exact||hasShares?{qp}:{}),period_model:pe.model,h1_sd:pe.sd1,h1,period_agg:D.agg,tot:+r.t.toFixed(2),m:+r.m.toFixed(2),ph:+fi(r.m/D.team.sm).toFixed(4),fou:Ia&&Ih?+(Ia.fou+Ih.fou).toFixed(2):null,fta:Ia&&Ih?+(Ia.fta+Ih.fta).toFixed(2):null})}
 for(const p of D.players){if(!p.ok||!gioco(p))continue;const st=stato(p);if(st==="out")continue;
  for(const s in ST){let r;try{r=stima(p,s)}catch(e){continue}const P=[];for(let n=1;n<=70;n++){const v=r.P(n);P.push(+v.toFixed(3));if(v<.02)break}
   out.players.push({id:p.id,n:p.n,sq:p.sq,s,mu:+r.mu.toFixed(2),mins:Math.round(r.mins),st,P})}}
 try{out.oltre=intuizioni().map(o=>({id:o.p.id,s:o.s,n:o.n,pr:+o.pr.toFixed(3),tipo:o.tipo}))}catch(e){out.oltre=[]}
 try{out.cons=consigliate().map(x=>({id:x.p.id,s:x.s,n:x.n,pr:+x.pr.toFixed(3),sopra:x.sopra}))}catch(e){}
 return out};`;
try{vm.runInContext(code,sb)}catch(e){console.error("errore script:",e.message);process.exit(3)}
process.stdout.write(JSON.stringify(sb.__snap()));
