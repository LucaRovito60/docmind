# 🧠 DocMind - Intelligent Document Analysis

[![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)](https://www.apple.com/mac/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Integration-green?logo=chainlink)](https://github.com/hwchase17/langchain)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Storage-orange)](#)

DocMind è un sistema **Multi-Agente Locale** (MAS) progettato esclusivamente per macOS (Apple Silicon). Permette di caricare e interrogare grandi moli di documenti (`.pdf`, `.txt`, `.docx`) appoggiandosi a Vector DB e Large Language Model privati.

Nessun dato esce dalla macchina: **la privacy è garantita *by design***.

---

## 🏗️ Architettura di Sistema

Di seguito il diagramma di flusso dei dati all'interno dell'ecosistema DocMind:

```mermaid
graph LR
    User([Utente]) -->|Upload & Prompt| UI[Gradio UI]
    UI -->|Payload| Orch{Orchestrator}
    
    Orch -->|Routing| Ing[Ingester]
    Orch -->|Routing| Ret[Retriever]
    Orch -->|Routing| Ana[Analyst]
    Orch -->|Routing| Rep[Reporter]
    
    Ing -->|Vettorializzazione| DB[(ChromaDB)]
    Ret <-->|Hybrid Search| DB
    Ana <-->|Inferenza| LLM[[LM Studio]]
    Rep <-->|Sintesi| LLM
```

---

## 🛠️ Stack Tecnologico e Requisiti

Il sistema è architettato per un'esecuzione **100% offline**:

- **OS Supportato**: macOS (ottimizzazione nativa hardware per Apple Silicon M1/M2/M3).
- **Ambiente**: Python 3.11+ (Raccomandato ambiente virtuale).
- **Backend LLM**: **LM Studio** per inference Model Server.
- **RAG & VectorStore**: **Chroma DB** locale e Sentence-Transformers nativo su hardware `MPS`.
- **UI/Frontend**: Gradio (Blocks).
- **Core Framework**: LangChain, PyMuPDF, `python-docx`, runtimes compatibili *OpenAI-like* (es. LLaMA 3.1).

---

## 🚀 Istruzioni di Installazione

Segui in ordine preciso questi passaggi per configurare l'ambiente di sviluppo locale.

**1. Clone del Repository**
```bash
git clone https://github.com/tuo-utente/docmind.git
cd docmind
```

**2. Setup Ambiente Virtuale (Consigliato)**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Installazione Dipendenze**
```bash
pip install -r requirements.txt
```
> *Nota Architetturale*: Su macOS ARM64 ChromaDB aggancia in automatico l'`sqlite3` nativo di sistema. L'inclusione del workaround `pysqlite3-binary` è formalmente deprecata.

---

## ⚠️ Patch Obbligatoria Gradio (Post-Install)

A causa di un noto bug di retrocompatibilità tra `gradio_client` e `pydantic v2`, è **tassativo** applicare una patch per fixare il dictionary check non gestito post-installazione. 

Genera l'override eseguendo lo script Shell fornito:

```bash
./patch_gradio.sh
```

*(Lo script andrà automaticamente a rimpiazzare l'istruzione fallata sul file `utils.py` all'interno dei site-packages attivi del virtual environment)*.

---

## 🤖 Configurazione Backend LLM (LM Studio)

Affinché l'Orchestratore e l'Agente Analyst possano comunicare fluidamente, DocMind necessita di un modello attivo caricato in memoria via LM Studio.

1. **Avvia** l'app desktop LM Studio.
2. **Scarica** un modello fine-tuned compatibile (es. *Llama-3.1-8B-Instruct*).
3. **Spostati** nel tab **Local Server** (🚀).
4. **Verifica parametri di rete del Server**:
   - Porta di ascolto su Localhost: **`1234`**
   - **CORS** abilitato (FONDAMENTALE per le chiamate API dal layer Python).
5. **Clicca**: `Start Server`. 

> Il workflow interno del MAS si interfaccerà all'endpoint `http://localhost:1234/v1`.

---

## 💻 Avvio dell'Applicativo (UI)

A dipendenze installate e server LLM confermato in ascolto, avvia l'interfaccia Gradio:

```bash
python ui/app.py
```

L'app Web locale interattiva sarà esposta sul tuo browser al network host: **`http://127.0.0.1:7860`**

### 🔧 Troubleshooting Rapido: Porta Occupata
> 🚨 Se interrompi lo script e ottieni l'errore bloccante **`Address in use`** (Porta Occupata) al successivo avvio, procedi con l'eliminazione diretta tramite kill process di Gradio appeso. In un nuovo terminale, esegui:
```bash
lsof -ti :7860 | xargs kill -9
```

---

## 🕵️‍♂️ Architettura MAS (I 5 Agenti)

Il framework DocMind governa un grafo di calcolo modulare che smista il payload operativo a **5 Nodi Agente** specializzati:

- 🔵 **Agent 0 (Orchestrator)** - `orchestrator.py`  
  Il nodo master C&C. Intercetta gli intenti utente dalla ChatBot UI e determina il routing dinamico: query a vuoto (`SIMPLE`), document RAG intensivo (`COMPLEX`), o resoconti a scala vasta (`REPORT`).
  
- 🟢 **Agent 1 (Ingester)** - `ingester.py`  
  L'I/O Controller. Effettua validazione di formato (`.pdf`, `.docx`, `.txt`), controlla le limitazioni di memoria anti-bottleneck (max *50MB* limite per job) ed esegue lo split the chunking, emettendo i frammenti al DB in loop Batch processati.
  
- 🟡 **Agent 2 (Retriever)** - `retriever.py`  
  Il layer di **Hybrid Search**. Effettua semantic vector-retrieval (Dense Search) accoppiato integralmente al retrieval lessicale BM25 (Sparse Keyword Search). Unifica e ricalcola i pesi tramite `Alpha Fusion`, garantendo match eccellenti ed evadendo loss point per codici univoci e termini aspecifici.

- 🔴 **Agent 3 (Analyst)** - `analyst.py`  
  Il cluster deduttivo. Accorpa i nodi pre-elaborati dall'Agent 2, ne sintetizza coerenzialmente la semantica per evitare over-token e ricostruisce stringhe unificate iniettando referenze chiare alla fonte/nodi documentali. Affinché operi, richiede la VRAM e compute allocata dal LLM backend.

- 🟣 **Agent 4 (Reporter)** - `reporter.py`  
  Il layer di compressione asincrona. Interviene operando digest massivo sul corpus sintetico di log runtime formattando robusti report in Markdown. Utile per ottenere rapidi *Executive Summaries* direttivi (stretto limite a < 150 words) ed endpoint estrattivi per FAQ autogenerate dei doc target.

---

> *Sviluppato e ingegnerizzato da: Luca Rovito*
