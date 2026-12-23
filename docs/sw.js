// Rete per prima, copia salvata solo se non c'è connessione
self.addEventListener("install",e=>self.skipWaiting());
self.addEventListener("activate",e=>e.waitUntil(self.clients.claim()));
self.addEventListener("fetch",e=>{if(e.request.method!=="GET")return;
 e.respondWith(fetch(new Request(e.request,{cache:"reload"})).then(r=>{const c=r.clone();caches.open("v1").then(k=>k.put(e.request,c)).catch(()=>{});return r}).catch(()=>caches.match(e.request)))});
