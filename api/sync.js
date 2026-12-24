// Sincronizzazione del Portafoglio tra dispositivi.
// Il server conserva solo un blocco cifrato dal dispositivo (AES-GCM) sotto un identificativo
// derivato da nome utente e password: senza la password nessuno può leggerlo, nemmeno qui.
const URL_ = process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL;
const TOKEN = process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN;
const MAX = 400000;

async function cmd(args) {
  const r = await fetch(URL_, { method: "POST", headers: { Authorization: "Bearer " + TOKEN, "Content-Type": "application/json" }, body: JSON.stringify(args) });
  const j = await r.json();
  if (j.error) throw new Error(j.error);
  return j.result;
}

module.exports = async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (!URL_ || !TOKEN) return res.status(503).json({ errore: "archivio non collegato" });
  try {
    const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || "x";
    const k = "r:" + ip + ":" + Math.floor(Date.now() / 60000);
    const n = await cmd(["INCR", k]);
    if (n === 1) await cmd(["EXPIRE", k, 90]);
    if (n > 120) return res.status(429).json({ errore: "troppe richieste" });
    if (req.method === "GET") {
      const id = String((req.query && req.query.id) || "");
      if (!/^[0-9a-f]{64}$/.test(id)) return res.status(400).json({ errore: "id non valido" });
      const v = await cmd(["GET", "p:" + id]);
      return res.status(200).json(v ? JSON.parse(v) : {});
    }
    if (req.method === "POST") {
      let b = req.body;
      if (typeof b === "string") b = JSON.parse(b);
      const id = String((b && b.id) || ""), blob = b && b.blob;
      if (!/^[0-9a-f]{64}$/.test(id) || typeof blob !== "string" || blob.length > MAX) return res.status(400).json({ errore: "dati non validi" });
      await cmd(["SET", "p:" + id, JSON.stringify({ blob, t: Date.now() })]);
      return res.status(200).json({ ok: true });
    }
    return res.status(405).json({ errore: "metodo non consentito" });
  } catch (e) {
    return res.status(500).json({ errore: "errore del servizio" });
  }
};
