# Imparare a giocare ad Atari Pong mediante Deep Reinforcement Learning

- **Group ID**: Progetto individuale — Lorenzo La Rocca
- **Project ID**: 34 (Track 34)
- **Corso**: Deep Learning: Advanced Models and Methods, Università di Catania
- **Repository**: [Atari-Pong-Deep-RL](https://github.com/lorelarocca2001/Atari-Pong-Deep-RL)

---

## 1. Introduzione e obiettivo

Il Deep Reinforcement Learning combina l'apprendimento per rinforzo con l'approssimazione di funzioni mediante reti neurali, allo scopo di apprendere politiche decisionali a partire da osservazioni ad alta dimensionalità. Atari Pong offre un contesto controllato nel quale un agente deve imparare a intercettare una pallina in movimento, anticiparne la traiettoria e segnare punti contro un avversario utilizzando osservazioni visive e ricompense sparse.

L'obiettivo principale del progetto è implementare e addestrare una Deep Q-Network (DQN) convoluzionale capace di giocare efficacemente ad Atari Pong senza ricevere in ingresso caratteristiche geometriche progettate manualmente. Oltre a costruire una baseline competitiva, il progetto studia tre aspetti del processo di apprendimento: la scarsità delle ricompense, la sovrastima dei valori delle azioni e il compromesso tra esplorazione e sfruttamento. Un ulteriore obiettivo consiste nell'interpretare la politica appresa mediante analisi numeriche e visive, anziché basarsi esclusivamente sui punteggi finali.

Le ipotesi sperimentali sono che un feedback aggiuntivo per i colpi della racchetta possa migliorare la sample efficiency; che la separazione tra selezione e valutazione delle azioni mediante Double DQN possa ridurre la sovrastima empirica dei Q-values; e che differenti strategie di esplorazione possano influenzare la velocità di apprendimento e le prestazioni finali. Infine, si studia se le preferenze apprese siano coerenti con la geometria del gioco e se le informazioni visive del punteggio possano influenzare la politica.

## 2. Contributo e valore aggiunto

È stata sviluppata una pipeline modulare di Deep Reinforcement Learning in PyTorch per Atari Pong, comprendente un wrapper personalizzato dell'ambiente, preprocessing delle osservazioni, frame stacking, Experience Replay, gestione dell'addestramento, strategie di esplorazione configurabili, gestione dei checkpoint, valutazione e logging mediante Weights & Biases.

Il contributo del progetto non risiede nell'invenzione di algoritmi consolidati, ma nella loro implementazione, nel confronto sperimentale controllato e nella progettazione di metodologie specifiche per migliorare e interpretare il comportamento dell'agente. In particolare:

- **Exploration Strategies Ablation Study:** confronto tra le strategie ε-greedy lineare, esponenziale normalizzata e costante, per analizzarne l'impatto sulla velocità di apprendimento e sulle prestazioni finali.
- **Double DQN e analisi dell'overestimation bias:** implementazione del target Double DQN e sviluppo di una procedura quantitativa per confrontare i Q-values predetti con i ritorni scontati osservati empiricamente.
- **Reward Shaping:** progettazione di un `RallyDetector` euristico per identificare possibili intercettazioni della pallina e introdurre un segnale di ricompensa intermedio durante l'addestramento.
- **Interpretazione geometrica della politica:** progettazione di una metodologia basata sulla previsione della traiettoria della pallina, considerando i rimbalzi sulle pareti, e sulla costruzione di heatmap dell'azione dominante, dell'Action Gap medio e della copertura degli stati.
- **Score Occlusion e Paired Grad-CAM:** progettazione di un esperimento volto a investigare una possibile dipendenza subottimale della rete dalle informazioni visive del punteggio, combinando analisi delle prestazioni, confronto delle mappe di salienza e sensibilità delle decisioni.

Il principale valore aggiunto del progetto risiede nell'integrazione tra ottimizzazione dell'apprendimento e interpretabilità della politica, superando una valutazione puramente prestazionale per comprendere come l'agente organizzi le proprie preferenze decisionali in relazione alla dinamica del gioco e alle informazioni visive ricevute.

## 3. Dati utilizzati

### 3.1 Ambiente e generazione delle esperienze

A differenza dell'apprendimento supervisionato, il progetto non utilizza un dataset statico etichettato né una suddivisione tradizionale in training e test set. Le esperienze vengono generate dinamicamente attraverso l'interazione con l'ambiente `ALE/Pong-v5` mediante Gymnasium. Ogni environment step produce una transizione costituita dallo stato corrente, dall'azione selezionata, dalla ricompensa osservata, dallo stato successivo e dall'indicatore di fine episodio:

```math
e_t=(s_t,a_t,r_t,s_{t+1},d_t).
```

L'agente controlla la racchetta destra. Il wrapper personalizzato espone tre azioni discrete: NOOP, UP e DOWN, associate rispettivamente agli indici 0, 2 e 3 dell'ambiente. La ricompensa originale è +1 quando l'agente segna, −1 quando segna l'avversario e 0 negli altri casi. Normalmente un episodio termina quando uno dei giocatori raggiunge 21 punti. La ricompensa non scontata dell'episodio corrisponde alla differenza tra punti segnati e subiti.

Ogni configurazione è addestrata per 6.000.000 di environment step, generando complessivamente sei milioni di transizioni di training. Il Replay Buffer conserva al massimo 100.000 transizioni recenti: non costituisce un dataset permanente di tutte le esperienze. La valutazione viene eseguita in episodi separati, senza aggiornare i pesi né inserire transizioni nel buffer. La valutazione finale utilizza 100 episodi per configurazione, con seed 1000–1099 ed epsilon fisso pari a 0,01. Il seed di training è 42.

### 3.2 Preprocessing e rappresentazione dello stato

Le osservazioni originali sono immagini RGB di forma `(210, 160, 3)`. OpenCV converte ogni immagine in scala di grigi e ridimensiona l'intero frame a 84 × 84 pixel mediante interpolazione basata sull'area (`INTER_AREA`). Non vengono applicati cropping o tecniche convenzionali di data augmentation. I frame rimangono in formato `uint8` fino al forward pass della rete, durante il quale vengono convertiti in virgola mobile e divisi per 255.

Una deque a lunghezza fissa conserva i quattro frame preprocessati più recenti. Al reset, il primo frame viene ripetuto quattro volte; le osservazioni successive sostituiscono il frame più vecchio. Lo stato risultante ha forma `(4, 84, 84)` in formato channel-first. Il frame stacking fornisce informazioni temporali dalle quali la rete può inferire il movimento, generalmente non ricavabile da una singola immagine. La rete riceve batch di forma `(B, 4, 84, 84)`.

## 4. Metodologia e architettura

### 4.1 Architettura della baseline

La baseline è una DQN convoluzionale con tre layer convoluzionali e una testa fully connected per la stima dei valori delle azioni. Negli esperimenti definitivi tutte le attivazioni dei layer nascosti sono ReLU. Le tre uscite sono stime reali non vincolate del ritorno scontato associato a NOOP, UP e DOWN, non probabilità di classe.

| Layer | Configurazione | Forma in uscita (batch escluso) |
| --- | --- | --- |
| Input | Quattro frame grayscale | 4 × 84 × 84 |
| Conv1 + ReLU | 32 filtri, 8 × 8, stride 4 | 32 × 20 × 20 |
| Conv2 + ReLU | 64 filtri, 4 × 4, stride 2 | 64 × 9 × 9 |
| Conv3 + ReLU | 64 filtri, 3 × 3, stride 1 | 64 × 7 × 7 |
| Flatten | — | 3136 |
| Fully connected + ReLU | 512 unità | 512 |
| Output lineare | 3 valori delle azioni | 3 |

<p align="center">
  <img src="../figures/dqn_architecture.svg" alt="Architettura della DQN implementata" width="100%">
</p>

<p align="center">
  <em>Figura 1. Architettura della DQN: stack di quattro frame, tre layer convoluzionali con ReLU e testa fully connected con tre Q-values in uscita.</em>
</p>

L'Online Network, parametrizzata da $`\theta`$, viene ottimizzata mediante backpropagation. Una Target Network con la stessa architettura e parametri $`\theta^-`$ fornisce target di bootstrap più stabili. Viene inizializzata a partire dalla rete online e sincronizzata periodicamente mediante copia integrale dei parametri.

### 4.2 Algoritmo di apprendimento

La DQN approssima la funzione valore-azione ottimale utilizzando l'equazione di ottimalità di Bellman. Per ciascuna transizione campionata, il target della DQN standard è:

```math
y_t=r_t+\gamma(1-d_t)\max_{a'}Q_{\theta^-}(s_{t+1},a').
```

Il Temporal Difference Error è $`\delta_t=y_t-Q_\theta(s_t,a_t)`$. Nell'implementazione, sia `terminated` sia `truncated` attivano il flag `done` memorizzato, annullando quindi il bootstrap.

L'Online Network viene ottimizzata mediante Adam e la media della Smooth L1 Loss (equivalente alla Huber Loss con soglia 1):

```math
\mathcal L(\theta)=\frac{1}{B}\sum_{i=1}^{B}\ell(\delta_i),
```

```math
\ell(\delta)=\begin{cases}\frac{1}{2}\delta^2 & |\delta|\leq 1,\\ |\delta|-\frac{1}{2} & |\delta|>1.\end{cases}
```

L'Experience Replay riduce la dipendenza temporale all'interno dei minibatch e consente di riutilizzare le transizioni. Il campionamento è uniforme e senza reinserimento all'interno di ciascun minibatch. Quando il buffer è pieno, le esperienze più vecchie vengono eliminate. Il calcolo del target è escluso dal grafo dei gradienti; soltanto l'Online Network viene aggiornata da Adam.

Durante il training, la politica epsilon-greedy seleziona un'azione casuale uniforme con probabilità $`\epsilon`$, altrimenti seleziona $`\arg\max_a Q_\theta(s,a)`$. Il ramo casuale può selezionare anche l'azione greedy.

### 4.3 Configurazione sperimentale

| Iperparametro | Valore |
| --- | ---: |
| Budget di training | 6.000.000 environment step |
| Seed di training | 42 |
| Capacità del Replay Buffer | 100.000 transizioni |
| Warmup | 20.000 environment step |
| Batch size | 32 |
| Frequenza aggiornamento online | Ogni 4 environment step |
| Sincronizzazione Target Network | Ogni 2.000 environment step |
| Learning rate | 0,0001 |
| Discount factor | 0,99 |
| Ottimizzatore | Adam |
| Loss | Smooth L1 (Huber) |
| Epsilon baseline | 1,0 → 0,05, decadimento lineare in 500.000 step |
| Valutazione periodica | 5 episodi ogni 50.000 step, epsilon 0,01 |
| Valutazione finale | 100 episodi, epsilon 0,01, seed 1000–1099 |

La pipeline utilizza file di configurazione YAML per separare i parametri sperimentali dalla logica implementativa. I checkpoint consentono di ripristinare reti, ottimizzatore, Replay Buffer, stato dell'ambiente, frame stack e avanzamento dell'addestramento. Weights & Biases monitora ricompense di training, loss, esplorazione e metriche di valutazione. Le ricompense originali vengono registrate separatamente da quelle modificate per garantire la confrontabilità. L'addestramento di tutte le configurazioni sperimentali è stato condotto su Google Colab utilizzando una GPU NVIDIA Tesla T4.

Ogni configurazione sperimentale introduce una modifica specifica rispetto alla baseline, al fine di analizzarne individualmente l'impatto sulla dinamica dell'apprendimento e sulle prestazioni finali dell'agente.

### 4.4 Reward Shaping

La ricompensa standard di Pong non premia direttamente le intercettazioni riuscite della pallina. Per fornire un segnale di apprendimento più frequente, viene introdotto un bonus di +0,05, definendo la ricompensa modificata:

```math
r'_t=r_t+0.05I_t
```

dove $`I_t`$ è una variabile binaria che indica se viene riconosciuto un possibile colpo della racchetta mediante il RallyDetector euristico.

**Funzionamento del RallyDetector euristico.** Il rilevatore analizza la coordinata orizzontale della pallina estratta dai frame RGB originali e mantiene due variabili interne: `previous_x`, contenente l'ultima posizione orizzontale osservata, e `previous_direction`, contenente l'ultima direzione di movimento non nulla.

Alla prima rilevazione viene inizializzata la posizione, mentre a ogni osservazione successiva si calcola lo spostamento orizzontale e se ne determina il segno:

```math
\Delta x_t=x_t-x_{t-1},\qquad d_t^{x}=\mathrm{sign}(\Delta x_t).
```

Un possibile colpo viene segnalato quando sono soddisfatte contemporaneamente tre condizioni:

- L'ultima direzione non nulla è positiva (movimento verso destra).
- La direzione corrente è negativa (movimento verso sinistra).
- La coordinata precedente soddisfa `previous_x >= 115`, identificando la regione prossima alla racchetta dell'agente.

Ad esempio, considerando le coordinate successive 110, 118, 123 e 119, l'ultima osservazione determina un'inversione della direzione da +1 a −1 con posizione precedente pari a 123. Il detector restituisce pertanto `True`, segnalando un possibile colpo.

In caso di spostamento nullo, viene conservata l'ultima direzione non nulla. Lo stato interno viene azzerato quando la pallina non viene rilevata, viene assegnato un punto o termina l'episodio.

Il wrapper dell'ambiente applica il bonus quando il detector segnala un possibile colpo, escludendo le transizioni in cui viene assegnato un punto o termina l'episodio. La ricompensa modificata viene memorizzata nel Replay Buffer e utilizzata nel calcolo del TD Target, mentre quella originale viene utilizzata per il monitoraggio delle prestazioni e la valutazione dell'agente.

Il rilevamento è di natura euristica, poiché non verifica direttamente la collisione né l'allineamento verticale tra pallina e racchetta, e può pertanto produrre falsi positivi e mancate rilevazioni. Inoltre, il bonus introdotto non è potential-based e non garantisce quindi la preservazione della politica ottimale originale.

### 4.5 Double DQN

La DQN standard utilizza il massimo delle stime della Target Network sia per selezionare sia per valutare l'azione. L'operatore massimo applicato a stime rumorose può introdurre un bias positivo. Double DQN separa le due operazioni:

```math
a^*=\arg\max_{a'}Q_\theta(s_{t+1},a'),
```

```math
y_t^{\mathrm{DDQN}}=r_t+\gamma(1-d_t)Q_{\theta^-}(s_{t+1},a^*).
```

Le due reti, l'architettura, il meccanismo di replay e il procedimento di ottimizzazione rimangono invariati. La modifica riguarda esclusivamente il target di bootstrap.

Per studiare la qualità delle stime, i Q-values delle azioni eseguite vengono confrontati con i ritorni scontati osservati lungo le traiettorie di valutazione, calcolati a ritroso dalla fine di ogni episodio. L'errore empirico con segno è $`e_t=Q_\theta(s_t,a_t)-\hat G_t`$, con $`\hat G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}`$. Si riportano l'errore medio con segno, l'errore assoluto medio, RMSE e la proporzione di errori positivi. Il riferimento è un ritorno campionato secondo la politica di valutazione eseguita, non la funzione Q ottimale sconosciuta.

### 4.6 Strategie di esplorazione

La strategia di esplorazione determina il compromesso tra la raccolta di nuove esperienze (exploration) e lo sfruttamento delle conoscenze già acquisite dall'agente (exploitation). Per analizzare l'impatto di tale compromesso sulla dinamica dell'apprendimento e sulle prestazioni finali, viene condotto un Ablation Study confrontando tre strategie di gestione del parametro epsilon della politica epsilon-greedy.

Sia $`t`$ il numero di environment step trascorsi e sia:

```math
f(t)=\min\left(\frac{t}{500000},1\right)
```

la frazione normalizzata della fase di decadimento.

**Linear Decay (Baseline).** Il parametro epsilon decresce linearmente da 1,0 a 0,05 durante i primi 500.000 environment step, favorendo una transizione graduale dall'esplorazione allo sfruttamento:

```math
\epsilon_{\mathrm{linear}}(t)=1-0.95f(t)
```

**Normalized Exponential Decay.** Il parametro epsilon diminuisce più rapidamente durante le fasi iniziali dell'addestramento, consentendo un passaggio anticipato verso lo sfruttamento. La normalizzazione della funzione esponenziale garantisce gli stessi valori iniziale e finale della strategia lineare e la stessa durata del decadimento. Il parametro di curvatura è fissato a 5:

```math
\epsilon_{\mathrm{exp}}(t)=0.05+0.95\frac{e^{-5f(t)}-e^{-5}}{1-e^{-5}}
```

**Constant Epsilon.** Il parametro epsilon viene mantenuto costante a 0,05 durante l'intero addestramento, eliminando la fase iniziale di esplorazione intensiva e privilegiando fin dall'inizio lo sfruttamento delle stime correnti della rete:

```math
\epsilon_{\mathrm{constant}}(t)=0.05
```

A partire da 500.000 environment step, tutte e tre le configurazioni condividono la stessa probabilità di esplorazione. Le differenze riguardano quindi la gestione dell'esplorazione durante la fase iniziale dell'addestramento, che può influenzare la distribuzione delle esperienze raccolte nel Replay Buffer e, conseguentemente, il successivo processo di apprendimento.

L'architettura della rete, il budget di training e gli altri iperparametri vengono mantenuti invariati, al fine di isolare sperimentalmente l'impatto delle differenti strategie di esplorazione.

<p align="center">
  <img src="../figures/epsilon_decay_strategies.png" alt="Confronto delle strategie di gestione del parametro epsilon" width="75%">
</p>

<p align="center">
  <em>Figura 2. Evoluzione del parametro epsilon in funzione degli environment step per le tre strategie di esplorazione: Linear Decay, Normalized Exponential Decay e Constant Epsilon.</em>
</p>

### 4.7 Visualizzazione e interpretabilità della politica

Al fine di comprendere il comportamento decisionale dell'agente oltre le metriche prestazionali, viene condotta un'analisi quantitativa e qualitativa della politica appresa dalla DQN. L'analisi considera la distribuzione degli errori temporali, le preferenze relative tra le azioni, la coerenza geometrica delle decisioni e la rilevanza delle informazioni visive.

Il checkpoint finale della baseline viene analizzato su 100 episodi utilizzando una politica puramente greedy (epsilon pari a 0) e seed compresi tra 1000 e 1099, senza effettuare aggiornamenti dei parametri della rete.

**Temporal Difference Error.** La distribuzione degli errori TD, sia con segno sia in valore assoluto, viene analizzata per valutare la coerenza delle stime della rete con i rispettivi target di bootstrap:

```math
\delta_t=r_t+\gamma(1-d_t)\max_{a'}Q_{\theta^-}(s_{t+1},a')-Q_\theta(s_t,a_t).
```

Valori contenuti dell'errore TD indicano una maggiore coerenza con il target negli stati osservati, senza necessariamente implicare una stima accurata della funzione valore-azione ottimale.

**Action Advantages.** Per analizzare le preferenze relative tra le azioni indipendentemente dal livello medio dei Q-values di uno stato, vengono definiti i valori centrati:

```math
A_c(s,a)=Q(s,a)-\frac{1}{3}\sum_{b\in\mathcal A}Q(s,b).
```

Un valore positivo indica che l'azione presenta un Q-value superiore alla media delle azioni disponibili, mentre un valore negativo indica un Q-value inferiore alla media. La visualizzazione temporale di tali valori permette di osservare come le preferenze della rete evolvano durante una partita.

Questa quantità rappresenta una misura descrittiva e non una funzione advantage appresa indipendentemente.

**Modellazione geometrica dell'intercettazione.** Per interpretare le decisioni dell'agente in relazione alla dinamica del gioco, le posizioni della pallina e della racchetta vengono estratte dai frame RGB mediante euristiche di elaborazione delle immagini. Le componenti della velocità della pallina vengono stimate attraverso osservazioni valide successive.

Per una pallina in movimento verso la racchetta dell'agente, il tempo stimato al piano di contatto è:

```math
T=\frac{x_c-x_b}{v_x},
```

dove $`x_c`$ rappresenta la coordinata orizzontale del piano di contatto, $`x_b`$ la posizione orizzontale corrente della pallina e $`v_x`$ la componente orizzontale della velocità stimata.

La posizione verticale prevista al momento dell'intercettazione viene calcolata assumendo una velocità costante tra le riflessioni sulle pareti orizzontali. Indicando con $`y_{\min}`$ e $`y_{\max}`$ i limiti verticali del movimento della pallina e ponendo $`L=y_{\max}-y_{\min}`$, si ottiene:

```math
z=(y_b+v_yT-y_{\min})\bmod(2L),
```

```math
y_{\mathrm{pred}}=y_{\min}+\min(z,2L-z).
```

Lo spostamento verticale normalizzato tra la posizione prevista della pallina e il centro della racchetta è quindi definito come:

```math
\Delta y=\frac{y_{\mathrm{pred}}-y_p}{H},
```

dove $`H=210`$ rappresenta l'altezza del frame RGB originale e $`y_p`$ la coordinata verticale del centro della racchetta.

Valori negativi indicano un'intercettazione prevista sopra la racchetta, valori positivi un'intercettazione prevista sotto di essa e valori prossimi allo zero un sostanziale allineamento.

<p align="center">
  <img src="../figures/geometric_interception.PNG" alt="Schema della modellazione geometrica dell’intercettazione" width="100%">
</p>

<p align="center">
  <em>Figura 3. Schema illustrativo della stima del tempo di contatto, della proiezione della traiettoria con riflessioni e dello spostamento verticale normalizzato. Si adotta la convenzione delle coordinate immagine, con y crescente verso il basso (i limiti verticali nello schema sono invertiti).</em>
</p>

**Costruzione delle Policy Heatmaps.** Le osservazioni valide con tempo stimato all'intercettazione compreso tra 0 e 30 environment step, estremi esclusi, vengono raggruppate in una griglia non uniforme di 13 × 9 celle, con maggiore risoluzione in prossimità dell'allineamento verticale. A partire da tale rappresentazione vengono costruite tre heatmap:

- **Dominant Action:** rappresenta l'azione greedy selezionata più frequentemente in ciascuna cella, consentendo di analizzare la coerenza delle decisioni rispetto alla geometria dell'intercettazione.
- **Mean Action Gap:** rappresenta il valore medio, per ciascuna cella, della differenza tra il maggiore e il secondo maggiore Q-value, permettendo di individuare le regioni in cui la rete discrimina maggiormente le azioni.
- **State Coverage:** rappresenta il numero di osservazioni appartenenti a ciascuna cella, fornendo informazioni sul supporto empirico delle altre due visualizzazioni.

Per la costruzione della Mean Action Gap Heatmap, l'Action Gap viene definito come:

```math
G(s)=Q_{(1)}(s)-Q_{(2)}(s),
```

dove $`Q_{(1)}(s)`$ e $`Q_{(2)}(s)`$ rappresentano rispettivamente il maggiore e il secondo maggiore Q-value nello stato considerato. Un gap elevato indica una preferenza più marcata per l'azione greedy rispetto alla migliore alternativa, ma non costituisce una misura calibrata della confidenza della rete.

Le prime due heatmap richiedono almeno 20 osservazioni provenienti da almeno due episodi distinti per cella. In caso di parità tra le frequenze delle azioni più frequenti, non viene identificata un'unica azione dominante.

Tutte le informazioni geometriche vengono estratte esclusivamente a fini di interpretabilità e non vengono mai fornite in ingresso alla DQN.

**Grad-CAM.** Per analizzare la rilevanza delle informazioni visive rispetto alle decisioni dell'agente, Grad-CAM viene adattata al contesto del Deep Reinforcement Learning utilizzando come quantità target il Q-value di un'azione selezionata, anziché uno score di classificazione.

Date le feature map $`F^k`$ di un layer convoluzionale, di dimensioni spaziali $`h\times w`$, vengono calcolati i pesi:

```math
\alpha_k=\frac{1}{hw}\sum_{i,j}\frac{\partial Q(s,a)}{\partial F^k_{ij}}.
```

La mappa di salienza positiva è ottenuta mediante:

```math
M=\mathrm{ReLU}\left(\sum_k\alpha_kF^k\right).
```

Viene selezionato il primo layer convoluzionale (`features.0`), caratterizzato da una risoluzione spaziale di 20 × 20, per ottenere una localizzazione spaziale più fine rispetto agli strati convoluzionali successivi, considerata la ridotta dimensione degli oggetti presenti in Atari Pong.

Questa scelta differisce dall'applicazione convenzionale di Grad-CAM all'ultimo layer convoluzionale e non garantisce necessariamente una maggiore fedeltà delle spiegazioni.

### 4.8 Score Occlusion e Paired Grad-CAM

L'osservazione qualitativa delle mappe Grad-CAM evidenzia la presenza di salienza anche nella regione dell'immagine contenente il punteggio. Tale osservazione motiva un esperimento volto a investigare se la dipendenza della rete dalle informazioni visive presenti in questa regione possa risultare subottimale rispetto alle prestazioni di gioco.

**Score Occlusion.** L'intervento consiste nell'oscuramento della regione superiore del frame RGB originale, sostituendo le prime 22 righe dell'immagine con il colore di sfondo dominante della regione selezionata. L'operazione viene eseguita prima della conversione in scala di grigi, del ridimensionamento e del frame stacking.

Vengono confrontate due condizioni sperimentali:

- **Original Input:** osservazioni originali, senza alterazioni.
- **Score-Occluded Input:** osservazioni nelle quali viene oscurata la regione contenente il punteggio.

Entrambe le condizioni utilizzano lo stesso checkpoint della baseline, senza riaddestramento o aggiornamento dei parametri della rete. Ciascuna condizione viene valutata su 100 episodi, utilizzando gli stessi seed (1000–1099), epsilon pari a 0,01 e la ricompensa originale dell'ambiente.

Il confronto permette di analizzare l'effetto dell'intervento visivo sulle prestazioni dell'agente, mantenendo invariati il modello e il protocollo di valutazione.

**Paired Grad-CAM.** Per analizzare l'effetto dell'occlusione sulle mappe di salienza e sulle decisioni della rete, viene condotto un ulteriore esperimento su 300 stati campionati ogni cinque environment step da una traiettoria generata utilizzando l'input originale, con seed 1000, epsilon pari a 0,01 e un massimo di 1.500 environment step.

Per ciascuno stato vengono costruiti due input corrispondenti alla medesima configurazione di gioco: uno originale e uno con la regione del punteggio oscurata.

Le mappe Grad-CAM vengono calcolate utilizzando come target, in entrambe le condizioni, l'azione greedy selezionata dalla rete sull'input originale. Le visualizzazioni appaiate condividono lo stesso massimo di normalizzazione, rendendo confrontabile l'intensità relativa delle mappe all'interno di ciascuna coppia.

L'analisi quantitativa considera tre metriche.

**Score Region Saliency Fraction.** Misura la frazione della massa complessiva della mappa Grad-CAM localizzata nella regione del punteggio:

```math
S_{\mathrm{score}}(M)=\frac{\sum_{(i,j)\in\Omega_{\mathrm{score}}}M_{ij}}{\sum_{(i,j)\in\Omega}M_{ij}},
```

dove $`\Omega_{\mathrm{score}}`$ rappresenta la regione del punteggio e $`\Omega`$ l'intero dominio spaziale della mappa di salienza. Le coppie in cui almeno una mappa presenta massa complessiva nulla vengono escluse dal confronto appaiato delle frazioni di salienza.

**Action Change Rate (ACR).** Misura la proporzione di stati per i quali l'oscuramento della regione del punteggio modifica l'azione greedy selezionata dalla rete:

```math
\mathrm{ACR}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[a_i^{\mathrm{orig}}\neq a_i^{\mathrm{occ}}\right],
```

dove $`N`$ è il numero di stati campionati, $`a_i^{\mathrm{orig}}`$ e $`a_i^{\mathrm{occ}}`$ rappresentano le azioni greedy ottenute rispettivamente dall'input originale e da quello oscurato e $`\mathbf{1}`$ è la funzione indicatrice.

**Mean Absolute Q-value Difference.** Quantifica la variazione media delle stime dei Q-values prodotta dall'intervento visivo, considerando tutte le azioni disponibili:

```math
D_Q=\frac{1}{N|\mathcal A|}\sum_{i=1}^{N}\sum_{a\in\mathcal A}\left|Q_\theta(s_i^{\mathrm{orig}},a)-Q_\theta(s_i^{\mathrm{occ}},a)\right|.
```

Le tre metriche consentono di distinguere gli effetti dell'occlusione sulla rilevanza visiva, sulla selezione delle azioni e sulle stime dei valori delle azioni. Il loro confronto con le prestazioni aggregate dell'agente permette di investigare una possibile dipendenza subottimale dalle informazioni presenti nella regione del punteggio.

<p align="center">
  <img src="../figures/score_occlusion_analysis_diagram.PNG" alt="Schema illustrativo del protocollo Score Occlusion" width="100%">
</p>

<p align="center">
  <em>Figura 4. Schema concettuale dell’occlusione del punteggio e delle analisi associate. La valutazione prestazionale usa epsilon pari a 0,01; le mappe Grad-CAM e le azioni greedy sono confrontate sugli stessi stati appaiati, non su episodi distinti. Le mappe raffigurate sono illustrative e non costituiscono risultati sperimentali.</em>
</p>

## 5. Risultati e discussione

### 5.1 Prestazioni finali

**Tabella 1.** Valutazione finale a sei milioni di environment step, utilizzando le ricompense originali di Pong in tutte le configurazioni. Le deviazioni standard descrivono la variabilità tra episodi di valutazione, non tra esecuzioni indipendenti di training.

| Modello | Reward medio | Std | Mediana | Min | Max | Win Rate | Differenza dalla baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN baseline | 17,75 | 1,84 | 18 | 11 | 21 | 100% | — |
| DQN + Reward Shaping | **18,81** | 1,55 | 19 | 14 | 21 | 100% | +1,06 |
| Double DQN | 18,79 | 1,56 | 19 | 14 | 21 | 100% | +1,04 |
| DQN + Constant Epsilon | 18,38 | 1,84 | 18 | 13 | 21 | 100% | +0,63 |
| DQN + Exponential Decay | 17,31 | 2,22 | 18 | 11 | 21 | 100% | −0,44 |

Tutte le cinque configurazioni vincono tutte le 100 partite valutate. Di conseguenza, la Win Rate da sola non distingue le prestazioni; il reward medio descrive il margine di vittoria. Reward Shaping e Double DQN ottengono i reward osservati più elevati e una minore variabilità tra episodi rispetto alla baseline. La differenza di 0,02 punti tra loro è troppo piccola per stabilire una superiorità sulla base delle sole statistiche riassuntive.

### 5.2 Velocità di apprendimento e Reward Shaping

La sample efficiency viene misurata descrittivamente mediante il primo attraversamento registrato della soglia +10 nella media mobile del reward originale degli ultimi 100 episodi di training. Non si tratta di una misura della convergenza persistente né del tempo effettivo di addestramento.

**Tabella 2.** Primo raggiungimento della soglia +10.

| Modello | Environment step | Riduzione rispetto alla baseline |
| --- | ---: | ---: |
| Baseline | 3.040.975 | — |
| Reward Shaping | 1.862.005 | 38,8% |
| Double DQN | 2.806.592 | 7,7% |
| Exponential Decay | 2.209.347 | 27,3% |
| Constant Epsilon | 1.717.075 | 43,5% |

<p align="center">
  <img src="../figures/20261110_013313_dqn_baseline/learning_curves/comparison_reward_shaping_baseline.png" alt="Curve di apprendimento del Reward Shaping" width="80%">
</p>

<p align="center">
  <em>Figura 5. Curve di apprendimento che confrontano le ricompense originali della baseline e della configurazione Reward Shaping.</em>
</p>

Reward Shaping raggiunge la soglia +10 molto prima e migliora il reward medio finale di 1,06 punti. Un segnale positivo intermedio per possibili intercettazioni costituisce una spiegazione plausibile: fornisce feedback prima che termini uno scambio. La valutazione senza bonus artificiale mostra che il miglioramento si riflette nelle effettive prestazioni di gioco, anziché nel semplice accumulo di ricompense aggiuntive. L'esperimento non isola tuttavia il meccanismo causale né determina l'entità ottimale del bonus.

### 5.3 Double DQN e sovrastima empirica

**Tabella 3.** Errori di stima dei Q-values rispetto ai ritorni scontati campionati.

| Metrica | Baseline | Double DQN |
| --- | ---: | ---: |
| Errore medio con segno | 0,29173 | 0,13417 |
| MAE | 0,34038 | 0,26491 |
| RMSE | 0,46682 | 0,36641 |
| Percentuale di errori positivi | 80,86% | 56,50% |

Double DQN riduce l'errore medio con segno di circa il 54% e la percentuale di errori positivi di 24,36 punti percentuali. Diminuiscono anche MAE e RMSE. I risultati sono coerenti con la motivazione teorica della separazione tra selezione e valutazione dell'azione. Il reward medio finale aumenta di 1,04 punti, sebbene la baseline raggiunga prima le soglie iniziali zero e +5. Le evidenze indicano una minore sovrastima empirica sulle traiettorie osservate, non una misurazione diretta del bias rispetto a $`Q^*`$ né la dimostrazione che tale riduzione causi il miglioramento del reward.

### 5.4 Ablation delle strategie di esplorazione

<p align="center">
  <img src="../figures/20261110_013313_dqn_baseline/learning_curves/epsilon_greedy_comparison.png" alt="Confronto delle curve di apprendimento delle strategie epsilon-greedy" width="80%">
</p>

<p align="center">
  <em>Figura 6. Confronto tra Linear Decay, Normalized Exponential Decay e Constant Epsilon: media mobile del reward originale degli ultimi 100 episodi di training.</em>
</p>

Constant Epsilon raggiunge la soglia +10 con il 43,5% di step in meno rispetto al decadimento lineare e ottiene il reward medio finale più elevato tra le varianti di esplorazione. Il decadimento esponenziale normalizzato raggiunge +10 con il 27,3% di step in meno rispetto al decadimento lineare, ma il suo reward finale è inferiore di 0,44 punti. Raggiunge inoltre la soglia +15 prima delle altre due strategie. Questi risultati mostrano che un apprendimento iniziale più rapido non implica necessariamente prestazioni finali migliori.

L'epsilon iniziale più basso della configurazione costante potrebbe consentire di sfruttare prima le preferenze emergenti tra le azioni, modificando le esperienze nel Replay Buffer. Si tratta di una spiegazione plausibile, non di un effetto causale dimostrato. Dopo la fase di decadimento, tutte e tre le configurazioni utilizzano lo stesso epsilon, perciò le differenze successive non possono essere attribuite a differenti probabilità di esplorazione correnti.

### 5.5 Visualizzazione della politica

L'analisi greedy della baseline raccoglie 311.283 transizioni in 100 episodi, con reward medio di 18,51 e 249 punti complessivamente subiti. Il reward superiore a quello della Tabella 1 viene misurato con una diversa impostazione dell'esplorazione, non con un diverso modello addestrato.

L'errore TD medio con segno è −0,00267, la deviazione standard è 0,06334 e l'errore TD assoluto medio è 0,03574. Circa il 94,51% delle transizioni presenta un errore TD assoluto non superiore a 0,10. Questi valori indicano una discreta coerenza con i target TD generati dalla rete negli stati osservati; non dimostrano l'accuratezza delle stime della funzione Q ottimale.

Per l'analisi geometrica, 268.442 osservazioni presentano rilevazioni valide degli oggetti e 88.199 rientrano nel dominio definitivo delle heatmap di intercettazione. Delle 117 celle, 107 soddisfano i criteri di supporto.

<p align="center">
  <img src="../figures/20261110_013313_dqn_baseline/policy_analysis/policy_heatmap_interception_time.png" alt="Policy Heatmaps" width="100%">
</p>

<p align="center">
  <em>Figura 7. Azione dominante, Action Gap medio e copertura degli stati in funzione del tempo stimato all&#x27;intercettazione e dell&#x27;altezza relativa prevista.</em>
</p>

Negli stati a meno di due environment step stimati dal contatto, l'azione predominante è UP quando il target è sopra la racchetta (66,90%), NOOP quando è approssimativamente centrato (63,60%) e DOWN quando è sotto (78,90%). La regione centrale utilizza una tolleranza normalizzata di circa ±0,025, corrispondente a ±5,25 pixel dell'immagine originale. Queste frequenze descrivono la coerenza geometrica, non l'ottimalità verificata delle azioni.

L'Action Gap medio aumenta da 0,003965 nell'intervallo 20–30 step a 0,570863 nell'intervallo 0–2 step, una differenza di circa 144 volte. Ciò indica preferenze più marcate tra le azioni in prossimità del contatto imminente. Il comportamento si osserva in tutti i 100 episodi di valutazione confrontando le rispettive medie degli intervalli. Le curve dei valori centrati delle azioni completano le heatmap mostrando l'evoluzione delle preferenze lungo una traiettoria. Il gap non è una misura calibrata di confidenza e non garantisce la correttezza della decisione.

### 5.6 Score Occlusion e Paired Grad-CAM

L'osservazione qualitativa delle Grad-CAM evidenzia salienza positiva non soltanto intorno agli oggetti di gioco, ma anche nella regione del punteggio. L'esperimento di occlusione sulla baseline verifica se la rimozione di questa regione visiva modifica le prestazioni o le preferenze tra le azioni.

**Tabella 4.** Valutazione della baseline con e senza occlusione del punteggio.

| Metrica | Input originale | Input oscurato |
| --- | ---: | ---: |
| Reward medio | 17,75 | 18,84 |
| Std reward | 1,84 | 1,70 |
| Punti subiti medi | 3,25 | 2,16 |
| Win Rate | 100% | 100% |

Il reward medio migliora di 1,09 punti, corrispondenti a una riduzione del 33,54% dei punti subiti. Dei 100 episodi appaiati per seed, 55 migliorano, 18 rimangono invariati e 27 peggiorano. Un t-test per campioni appaiati restituisce $`t(99)=4.165`$ e $`p=6.67\times10^{-5}`$, con intervallo di confidenza al 95% pari a [0,57; 1,61] per la differenza media. Il test bilaterale di Wilcoxon per ranghi con segno restituisce $`p=8.82\times10^{-5}`$. I risultati supportano il miglioramento per questo checkpoint nelle condizioni dell'intervento studiato, subordinatamente alle ipotesi dell'analisi appaiata.

**Tabella 5.** Paired Grad-CAM e sensibilità decisionale della baseline.

| Metrica | Risultato |
| --- | ---: |
| Stati campionati | 300 |
| Coppie valide di mappe di salienza | 281 |
| Frazione media appaiata di salienza nella regione del punteggio | 26,03% → 14,32% |
| Riduzione relativa della frazione | 45,0% |
| Action Change Rate greedy | 16,0% (48/300) |
| Differenza assoluta media dei Q-values | 0,02415 |

L'intervento modifica le azioni greedy nonostante la configurazione di gioco sottostante rimanga invariata in ciascuno stato appaiato. La riduzione relativa della massa di salienza non dimostra che la rete attribuisca maggiore rilevanza alla pallina. Nel complesso, i risultati sono coerenti con una possibile dipendenza subottimale della baseline dalle informazioni presenti nella regione del punteggio. Quest'ultimo potrebbe comunque contenere informazioni utili sull'orizzonte residuo dell'episodio.

Le osservazioni preliminari riportate per le altre configurazioni suggeriscono differenze di reward più contenute in seguito all'occlusione. I risultati numerici completi non sono inclusi qui; pertanto non si sostiene né un'equivalenza formale tra condizioni per tutti i modelli, né un beneficio generalizzato sulle prestazioni. Rilevanza visiva, sensibilità delle singole decisioni e impatto aggregato sulle prestazioni devono essere considerati quantità distinte.

## 6. Conclusioni e limitazioni

Il progetto dimostra che una DQN convoluzionale può apprendere una politica efficace per Atari Pong direttamente da osservazioni visive impilate. A parità di budget sperimentale, tutti e cinque gli agenti addestrati raggiungono una Win Rate del 100% nella valutazione finale. Reward Shaping e Double DQN migliorano il reward finale osservato, mentre Constant Epsilon raggiunge per primo la soglia +10 durante il training. Le analisi di interpretabilità evidenziano una maggiore discriminazione tra le azioni in prossimità dell'intercettazione stimata e una politica generalmente coerente con la geometria del gioco. L'esperimento sul punteggio identifica inoltre una sensibilità a informazioni visive esterne all'interazione immediata tra pallina e racchetta.

Le principali limitazioni sono la singola esecuzione indipendente di training per configurazione, la natura euristica del rilevamento della pallina e dei colpi, il bonus di shaping non potential-based e l'utilizzo di ritorni campionati anziché dei valori attesi esatti delle azioni. Lo stimatore dell'intercettazione assume velocità costante tra le riflessioni e non è stato validato indipendentemente rispetto alle posizioni effettive di contatto. Gli intervalli delle heatmap sono stati affinati utilizzando i dati analizzati e gli stati consecutivi sono temporalmente correlati. I risultati Grad-CAM dipendono dal layer e dall'azione target selezionati; l'oscuramento del punteggio modifica un'intera regione e introduce un cambiamento nella distribuzione degli input, senza un'occlusione di controllo comparabile.

Il lavoro futuro dovrebbe dare priorità alla ripetizione del training con seed indipendenti, all'analisi di sensibilità del bonus di shaping e dei parametri di esplorazione, alla validazione del detector euristico e al potential-based reward shaping. Ulteriori esperimenti di interpretabilità potrebbero confrontare i layer Grad-CAM, introdurre maschere di controllo comparabili o manipolazioni mirate delle cifre, e validare le previsioni geometriche.

## 7. Informazioni aggiuntive

### 7.1 Ripartizione dei contributi

- **Lorenzo La Rocca**: unico contributore del progetto. Responsabile dell'implementazione e dell'integrazione dell'ambiente, della DQN e della pipeline di training, della configurazione e dell'esecuzione degli esperimenti, dell'analisi dei risultati quantitativi e qualitativi, della documentazione e della presentazione finale.

### 7.3 Riferimenti bibliografici

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518, 529–533. https://doi.org/10.1038/nature14236
- van Hasselt, H., Guez, A., and Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning*. Proceedings of AAAI. https://arxiv.org/abs/1509.06461
- Ng, A. Y., Harada, D., and Russell, S. (1999). *Policy invariance under reward transformations: Theory and application to reward shaping*. Proceedings of ICML.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. Proceedings of ICCV. https://arxiv.org/abs/1610.02391
- Bellemare, M. G. et al. (2013). *The Arcade Learning Environment: An Evaluation Platform for General Agents*. Journal of Artificial Intelligence Research, 47, 253–279. https://doi.org/10.1613/jair.3912