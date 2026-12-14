# Previsioni NBA automatiche

Ogni mezz'ora GitHub scarica calendario, risultati e infortuni, ricalcola le stime e aggiorna la pagina.
Il computer può restare spento.

1. Su github.com crea un archivio **pubblico** chiamato `jaco`.
2. Carica tutti questi file, compresa la cartella nascosta `.github`.
3. Settings → Actions → General → Workflow permissions → "Read and write permissions" → Save.
4. Settings → Pages → Deploy from a branch → `main`, cartella `/docs` → Save.
5. Actions → "Aggiorna previsioni" → Run workflow.

La pagina sarà su `https://TUONOME.github.io/jaco/`.
