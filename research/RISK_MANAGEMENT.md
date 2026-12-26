# Risk Management — v1 sperimentale, 26 dicembre 2026

**Scopo:** limitare l'esposizione delle scommesse, rendere esplicita l'incertezza e consentire una simulazione prima della registrazione manuale. Non modifica il motore predittivo e non dimostra un vantaggio economico reale. Scommettere comporta rischio di perdita; il budget è un tetto, non un obiettivo di spesa.

## Revisione del sistema precedente

Il calcolo esatto dei risultati con esiti binari indipendenti e la media della coda inferiore (20%) sono una base utile. La versione precedente distribuisce il residuo integralmente nel confronto tra piani e considera un sottoinsieme delle giocate aperte; un obiettivo giornaliero +40% può favorire profili con perdite concentrate. Le probabilità di eventi distinti non sono necessariamente indipendenti. Le nuove metriche contano tutte le registrazioni della giornata NBA (incluse chiuse e annullate, senza recuperare budget), conservano la registrazione manuale e l'analisi storica a budget pieno come confronto esplicitamente ipotetico.

## Letteratura e implicazioni

| Metodo | Implicazione per il progetto |
|---|---|
| J. L. Kelly Jr. (1956), [A New Interpretation of Information Rate](https://onlinelibrary.wiley.com/doi/abs/10.1002/j.1538-7305.1956.tb03809.x) | Per una scommessa binaria a quota decimale q, probabilità p nota e bankroll liquido: frazione teorica f=(pq−1)/(q−1), positiva. Massimizza la crescita logaritmica attesa nel modello, non il ROI di oggi. |
| Baker & McHale (2013), [Optimal Betting Under Parameter Uncertainty: Improving the Kelly Criterion](https://salford-repository.worktribe.com/output/1410355/optimal-betting-under-parameter-uncertainty-improving-the-kelly-criterion) | L'incertezza sui parametri giustifica riduzioni della frazione Kelly; il lavoro non valida una riduzione fissa specifica per NBA Statistics. |
| Busseti, Ryu & Boyd (2016), [Risk-Constrained Kelly Gambling](https://web.stanford.edu/~boyd/papers/kelly.html) | Modello con vincolo esplicito sul drawdown probabilistico. Approccio da confrontare in backtest, non implementato integralmente in v1. |
| Markowitz (1952), [Portfolio Selection](https://traders.berkeley.edu/papers/Markowitz.pdf) | Diversificazione e covarianza sono centrali. Una partita per evento limita concentrazione evidente ma non prova che le partite siano indipendenti. |
| Rockafellar & Uryasev (2000), [Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) | Expected Shortfall: misura la severità della coda, non solo il quantile. Il sito mostra il profitto medio del 20% peggiore e il 10° percentile del profitto. |
| Walsh & Joshi (2024), [Machine learning for sports betting: Should model selection be based on accuracy or calibration?](https://www.sciencedirect.com/science/article/pii/S266682702400015X) | Separare accuratezza e calibrazione probabilistica. Non estrapolare i risultati economici pubblicati al nostro motore. |

## Regole v1 (ipotesi da testare, non stime calibrate)

- B = tetto giornaliero; U = somma importi registrati nella giornata NBA, anche dopo la chiusura; R=max(0,B−U); N = posti residui della giornata. Se N=0, nessuna nuova allocazione.
- Tetto per posto = R/N arrotondato per difetto al centesimo. C = cassa libera del Portafoglio (solo quando è registrato un deposito positivo e il saldo è valido). Nessuna richiesta di depositare denaro. In assenza di C, si mostra il tetto, non un risultato Kelly.
- EV per euro = p·q−1, con p non arrotondata del motore e q effettivamente digitata dall'utente. Il piano generale usa invece le quote del feed, chiaramente distinte.
- Scenario di stress p_s = max(0,p−d), con d selezionabile 0/3/5/8 punti percentuali; default 5. Non è confidenza statistica.
- Simulazione: min(tetto per posto, C/N, 0,25·C·max(0,(p_s·q−1)/(q−1))), arrotondata per difetto. Un quarto di Kelly e l'haircut sono scelte cautelative euristiche, non ottime né validate.
- Nessun importo positivo se EV stress non positivo, evento iniziato, stesso incontro già registrato, limite esaurito. EV modello oltre 10% resta da verificare (coerente con l'avviso nella scheda della giocata). Se partita o dati incerti oppure la linea intera può produrre push, non si formula un importo. I mercati con rimborso richiedono un modello a tre esiti.
- Una possibile allocazione del piano usa al massimo un evento per incontro, ordinando per EV in euro nello scenario di stress tra candidati esistenti, e può lasciare non allocata tutta la somma. Non è il vero ottimo Kelly multi-evento.
- Portafoglio complessivo: esposizione di **tutte** le giocate aperte, anche altre giornate. Le probabilità congiunte sono mostrate solo per <=12 posizioni binarie, dati validi e incontri distinti; indipendenza è un'ipotesi. Lo stress comune usa un unico fattore uniforme con p_s marginali: dipendenza positiva estrema illustrativa, non correlazione ricavata dai dati.
- Le giocate e il Portafoglio conservano le meccaniche di sincronizzazione esistenti; preferenze di budget e stress sono locali al dispositivo. La simulazione non salva né modifica automaticamente puntate.

## Protocollo di validazione futura

1. Dataset storico con probabilità non arrotondate, timestamp, quote effettivamente disponibili pre-partita, mercati/linee, risultati e rimborsi. Nessuna informazione successiva alla decisione.
2. Walk-forward cronologico con calibrazione su finestre passate (reliability diagram, log-loss e Brier score per mercato, bin e fasce di p; intervalli di incertezza); evitare tuning sul test.
3. Confrontare con stesso tetto e capitale iniziale: nessuna esposizione, importi uguali, strategia precedente (incluso vincolo a budget pieno), Kelly frazionario stressato v1, approccio Kelly con vincolo drawdown e/o CVaR esplicito. Non forzare l'intero budget.
4. Registrare rendimento netto, ROI sul totale puntato, capitale minimo, drawdown massimo, ES 20%, frequenza giorni in perdita, rischio di esaurimento budget, numero eventi, quota di budget usata e dipendenza tra mercati; bootstrap a blocchi per giornate e sensibilità a p, quote, correlazioni.
5. Confronti fuori campione, poi paper tracking senza denaro; documentare anche esiti negativi. Prima di etichettare l'importo come “consigliato”, dimostrare stabilità e misurare errori di calibrazione. Nessun rendimento dichiarato per v1.

## Esempio matematico (simulato)

Budget 15 €, quattro posti: tetto 3,75 € a posto. Dopo una registrazione di 5 €, il residuo è 10 €, tre posti, tetto 3,33 €. Questo non è un obbligo di puntata. Con p esemplificativa 63% e q digitata 1,62, EV modello +2,06%, quota di pareggio p ≈61,73%; nello stress −5 pp EV −6,04%: importo simulato pari a zero. Il sito usa sempre p esatta, non il numero percentuale arrotondato nella scheda.

## Verifiche tecniche di questa revisione

27 controlli automatici su fixture archiviata e casi unitari simulati: 23 regressioni delle sezioni e delle registrazioni esistenti, 4 gruppi su tetti giornalieri e stress, distribuzione esatta, piano senza doppio incontro e aggiornamento della scheda/registrazione manuale. Sintassi JavaScript verificata. CSS responsive e menu compatto verificati funzionalmente nel DOM simulato; verifica visiva in browser mobile non completata (browser locale non avviabile). Nessun backtest del rendimento della nuova strategia svolto in questa revisione.
