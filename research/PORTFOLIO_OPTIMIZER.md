# Portfolio Optimizer · Continuità (sperimentale)

Scopo: simulare possibili piani della giornata NBA dopo aver registrato una o più giocate. Non richiede quote del feed e non identifica eventi reali. Non è un sistema di esecuzione o di raccomandazioni validate. La puntata manuale, gli eventi, Verifica, Portafoglio, il piano Kelly e i confronti precedenti rimangono invariati.

## Profilo

- Soglia di probabilità 68% o 70% (impostazione modificabile).
- Probabilità ipotizzata e quota decimale ipotetica identiche per tutte le nuove posizioni. Le quote 1,40/1,45/1,50 vengono confrontate a parità di probabilità; l'utente può modificare quella selezionata. Non si presume che queste combinazioni esistano sul mercato.
- Il margine 40–50% è interpretato come utile della singola vincita (quota 1,40–1,50), non ROI giornaliero atteso.
- Pareggio teorico p=1/q; con riduzione ipotetica d punti percentuali, la probabilità del modello deve superare 1/q+d/100 affinché l'EV resti positivo nello scenario. Il valore mostrato è approssimato a un decimale. Stress non calibrato, non misurato.
- Si contano tutte le registrazioni del giorno; le aperte usano quote, stake e probabilità registrate. Il profitto già realizzato è una costante R aggiunta a tutti gli scenari, non un obiettivo di recupero. Non si riutilizza il budget di posizioni chiuse o annullate.
- Tetto per nuova posizione: min(residuo/slot residui, cassa libera / numero di nuove posizioni simulabili quando conosciuta). Se la cassa non è nota, il confronto è puramente virtuale, con il tetto di spesa come unico limite. Al massimo 4 nuove posizioni, 8 complessive; non si forza la spesa.
- L'intera simulazione viene sospesa per dati mancanti, esiti a tre stati (push), probabilità invalide, partita condivisa o non identificata, più di otto aperte.

## Ricerca discreta e obiettivi

Per ogni quota e probabilità ipotizzate, enumera possibili importi positivi in una griglia simmetrica; passo minimo 0,50 € e massimo circa 1/8 del tetto, arrotondato per eccesso al mezzo euro, più il tetto esatto. Le permutazioni di importi su posizioni identiche sono equivalenti. L'intervallo consente fino a 4 nuove posizioni e include nessuna nuova esposizione. La ricerca è esatta **sulla griglia esplorata**, non un ottimo continuo e non un portafoglio realizzabile automaticamente.

L'allocazione viene esclusa se p è sotto il profilo, se p·q−1 supera 10% (stima da verificare), se p_s·q−1 ≤0 o se non c'è budget/capienza. Ripartizione uniforme è un benchmark puramente ipotetico visibile anche quando tali filtri non sono superati; non è una proposta.

Per ogni candidato, il motore già disponibile enumera tutti gli esiti binari indipendenti. Il profitto della giornata è

R + Σ stake_i × (quota_i × indicatore_vittoria_i − 1).

Si massimizza lessicograficamente la probabilità di risultato strettamente positivo nello scenario di probabilità ridotte; a parità, si minimizza la probabilità di perdita, si massimizza il risultato medio nel 20% peggiore e si minimizza l'importo nuovo. Il confronto include il piano senza nuove posizioni. La sola frequenza di giornate positive favorisce talvolta importi molto ridotti: non si incorpora un target di guadagno giornaliero non richiesto, né si massimizza automaticamente il ROI. Nessuna garanzia di continuità reale.

Si mostrano per ogni alternativa probabilità di giornata positiva (modello e stress), perdita (stress), risultato medio, Expected Shortfall inferiore (20%), perdita max, spesa non utilizzata. La tabella per numero di errori riporta probabilità condizionate all'ipotesi e media/intervallo del profitto della giornata. Viene mostrato un esempio estremo di dipendenza perfetta tramite fattore uniforme comune; non rappresenta una correlazione stimata.

## Validazione

- 28 controlli di regressione del sistema precedente + 3 gruppi unitari: distribuzione binaria (quattro ipotesi 70%, quota 1,50 → P(giornata positiva)=65,17% a parità di stake); saldo già realizzato; residuo, limite, cassa, scenario negativo, soglia e correlazioni; resa del DOM e assenza di mutazioni del registro.
- Test di anteprima standalone con esempio virtuale modificabile (nessuna connessione/account/portafoglio). Validazione visiva su dispositivi fisici non effettuata.
- Necessario walk-forward fuori campione con probabilità calibrate, verifica delle quote effettivamente ottenibili e correlazioni tra mercati; nessun risultato economico reale dichiarato. Il confronto con importi uguali, strategia senza nuove esposizioni, frazione Kelly e precedente piano va fatto a parità di limiti ed esposizione.

## Revisione UX — 27 dicembre

L'ottimizzatore è posizionato subito dopo il budget giornaliero. Importo e numero di nuove ipotesi, budget residuo, probabilità di giornata in utile (originale e prudente), perdita e peggior risultato sono direttamente leggibili. Le quote ipotetiche sono selezionabili con un tocco, con stima di pareggio prudente e importo simulato. Il confronto completo, il dettaglio delle soglie, gli esiti negativi e il metodo sono espandibili. La ricerca e i risultati numerici sono invariati; nessuna funzionalità viene rimossa. 32 gruppi di controlli complessivi, incluso il nuovo test di selezione e divulgazione progressiva; anteprima standalone verificata nel DOM simulato. La resa sui dispositivi fisici non è stata verificata.
