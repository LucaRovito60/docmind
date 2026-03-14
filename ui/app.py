import os
import sys
import logging
import gradio as gr

# Setup locale moduli import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.vector_store import VectorStore
from core.llm_client import LMStudioClient
from agents.ingester import IngesterAgent
from agents.retriever import RetrieverAgent
from agents.analyst import AnalystAgent
from agents.orchestrator import OrchestratorAgent
from agents.reporter import ReporterAgent

# --- Config Logging Base ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(name)s - %(message)s')
logger = logging.getLogger(__name__)

# Vengono usati flag per sapere se il client LLM è andato giù in partenza per non far crashare Gradio
is_llm_online = False

try:
    vector_store = VectorStore(collection_name="docmind_docs")
    llm_client = LMStudioClient()
    
    is_llm_online = llm_client.is_available()
    
    agent_ingester = IngesterAgent(vector_store=vector_store)
    agent_retriever = RetrieverAgent(vector_store=vector_store)
    agent_analyst = AnalystAgent(llm_client=llm_client)
    agent_orchestrator = OrchestratorAgent(llm_client=llm_client)
    agent_reporter = ReporterAgent(llm_client=llm_client)
    
except Exception as e:
    logger.critical(f"Inizializzazione fallita durante startup Globals: {str(e)}")
    raise e


# --- Callbacks UI Gradio ---
def handle_upload(files) -> str:
    """Callback caricamento file. Passa files al Ingester."""
    if not files:
        return ""
    
    out_msgs = []
    for f in files:
        # files di gradio sono object con proprietà 'name' come full_path locale
        success = agent_ingester.ingest_file(f.name)
        if success:
            out_msgs.append(f"✅ {os.path.basename(f.name)} indicizzato!")
        else:
            out_msgs.append(f"❌ Errore in: {os.path.basename(f.name)}.")
            
    return "\n".join(out_msgs)

def handle_chat(user_message, history):
    """
    Raccoglie le iterazioni della chat.
    Esegue il workflow: Query -> Retriever -> Context -> Analyst.
    """
    if not user_message:
        return "", history

    # history append (User)
    history.append([user_message, None])
    
    try:
        # Step 0: Orchestrator Intent Analysis
        routing_decision = agent_orchestrator.analyze_intent(user_message)
        route = routing_decision["route"]
        reason = routing_decision.get("reasoning", "")
        
        logger.info(f"UI Routing Decision: {route} (Reason: {reason})")
        
        # Per MVP trattiamo SIMPLE e COMPLEX in modo simile via Retriver -> Analyst, 
        # differenziando l'output per far capire all'utente l'intervento dell'orchestratore.
        # REPORT viene gestito con un fallback morbido, invitando a usare il bottone specifico.
        if route == "REPORT":
            answer = (f"*(Orchestrator ha identificato una richiesta di REPORT)*\n\n"
                      "Per generare report completi, riassunti o FAQ di un intero documento, "
                      "seleziona il file nel pannello a sinistra e usa il tasto 'Genera Report del Documento'.")
        else:
            # Step 1: Retrieval
            chunks = agent_retriever.retrieve(query=user_message, top_k=5)
            
            # Step 2: Generation
            raw_answer = agent_analyst.analyze_and_answer(user_query=user_message, retrieved_chunks=chunks)
            
            prefix = ""
            if route == "COMPLEX":
                prefix = "> 🤖 **Orchestrator**: *Rilevata query complessa/multi-documento. Richiesto ragionamento.* \n\n"
            
            answer = prefix + raw_answer
            
        # Aggiorna la storia (Assistant) rimpiazzando il "None"
        history[-1][1] = answer
    except Exception as e:
        logger.error(f"Errore UI Chat: {str(e)}")
        history[-1][1] = f"⚠️ Errore interno al sistema locale DocMind: {str(e)}"
        
    return "", history 

def check_status():
    """Ritorna lo stato locale del backend, e la lista DB"""
    lm_status = "🟢 ONLINE" if llm_client.is_available() else "🔴 OFFLINE (Avvia LM Studio a http://localhost:1234/v1)"
    docs = vector_store.get_all_indexed_files()
    doc_msg = ", ".join(docs) if docs else "Nessun documento nel DB."
    return f"**Stato Server LM Locale:** {lm_status}\n\n**Documenti Salvati ({len(docs)}):**\n{doc_msg}"

def clear_db():
    docs = vector_store.get_all_indexed_files()
    deleted = 0
    for d in docs:
        try:
            vector_store.delete_document(d)
            deleted += 1
        except:
            pass
    return f"Rimossi interamente {deleted} documenti. Dati di Chroma azzerati."
# --- Costruzione UI Layout ---
def handle_report(doc_name, history):
    if not history:
        history = []
    if not doc_name:
        history.append(["Richiesta report...", 
                        "⚠️ Nessun documento selezionato."])
        return history
    
    history.append([f"📑 Report: {doc_name}", 
                    "⏳ Generazione in corso..."])
    
    try:
        all_docs_data = vector_store.collection.get(
            where={"source": doc_name}
        )
        if not all_docs_data or not all_docs_data["documents"]:
            history[-1][1] = f"⚠️ Nessun testo trovato per: {doc_name}"
            return history
            
        full_text = "\n\n".join(all_docs_data["documents"])
        report_md = agent_reporter.create_full_report(
            title=doc_name, 
            context_text=full_text
        )
        history[-1][1] = report_md
        
    except Exception as e:
        logger.error(f"Errore Report: {str(e)}")
        history[-1][1] = f"⚠️ Errore: {str(e)}"
    
    return history


# --- Costruzione UI Layout ---
with gr.Blocks(title="DocMind Local MAS", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 DocMind - Intelligent Document Analysis")
    gr.Markdown("Agenti privati completamente locali su Apple Silicon (Inference Node: `LM Studio` | VectorDB: `Chroma`)")
    
    if not is_llm_online:
        gr.Markdown(
            "### 🚨 ATTENZIONE: LM Studio non è raggiungibile!\n"
            "Assicurati di aver avviato LM Studio e che il server locale sia in ascolto sulla porta `1234`.\n"
            "Il sistema partirà ugualmente per farti consultare i documenti caricati, "
            "ma le interrogazioni al Chatbot e la generazione di Report genereranno errore finché non lo avvii."
        )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Carica Base Dati")
            file_uploader = gr.File(file_types=[".pdf", ".txt", ".docx"], file_count="multiple", label="Trascina qui i tuoi Documenti")
            upload_status = gr.Textbox(label="Status Upload", lines=3, interactive=False)
            file_uploader.upload(handle_upload, inputs=[file_uploader], outputs=[upload_status])
            
            gr.Markdown("---")
            gr.Markdown("### Pannello Gestione Documenti")
            
            # Funzione helper che aggiorna il dropdown
            def refresh_docs_list():
                docs = vector_store.get_all_indexed_files()
                if not docs:
                    return gr.Dropdown(choices=[], value=None, label="Nessun documento indicizzato", interactive=False)
                return gr.Dropdown(choices=docs, value=docs[0], label="Documenti nell'indice", interactive=True)
                
            doc_dropdown = gr.Dropdown(choices=[], label="Caricamento in corso...", interactive=False)
            
            with gr.Row():
                btn_refresh_docs = gr.Button("🔄 Aggiorna Lista", size="sm")
                btn_delete_doc = gr.Button("🗑️ Elimina Selezionato", variant="stop", size="sm")
                
            # Funzione callback eliminazione testuale
            def delete_selected(doc_name):
                if not doc_name:
                    return "Seleziona prima un documento.", refresh_docs_list()
                try:
                    vector_store.delete_document(doc_name)
                    return f"✅ Documento '{doc_name}' eliminato con successo dal DB.", refresh_docs_list()
                except Exception as e:
                    return f"❌ Errore durante l'eliminazione: {str(e)}", refresh_docs_list()
            
            btn_report = gr.Button("📑 Genera Report del Documento", variant="primary")
            
            # Aggiornamento UI eventi
            btn_refresh_docs.click(refresh_docs_list, inputs=[], outputs=[doc_dropdown])
            btn_delete_doc.click(delete_selected, inputs=[doc_dropdown], outputs=[upload_status, doc_dropdown])
            
            # Demo load invocato all'apertura per popolare da subito la lista (necessario su Gradio Blocks.load)
            btn_status = gr.Button("Test di Rete (LM Studio)", variant="secondary")
            system_status = gr.Markdown(value="Premi per controllare se LM Studio è attivo sulla porta 1234.")
            btn_status.click(check_status, inputs=[], outputs=[system_status])

        with gr.Column(scale=2):
            gr.Markdown("### Interroga Agenti e Documenti")
            chat_box = gr.Chatbot(label="Assistente Analista (Llama 3 Local)", height=500)
            with gr.Row():
                txt_input = gr.Textbox(show_label=False, placeholder="Cosa cerchi o vuoi sapere dai tuoi documenti?", container=False, scale=4)
                btn_send = gr.Button("Invia", variant="primary", scale=1)
                
            # Intercettazioni invio:
            txt_input.submit(handle_chat, inputs=[txt_input, chat_box], outputs=[txt_input, chat_box])
            btn_send.click(handle_chat, inputs=[txt_input, chat_box], outputs=[txt_input, chat_box])
            
            # Binding del Bottone Report
            btn_report.click(handle_report, inputs=[doc_dropdown, chat_box], outputs=[chat_box])

    # Inizializza dinamicamente il dropdown all'avvio dell'app
    demo.load(refresh_docs_list, inputs=[], outputs=[doc_dropdown])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_api=False)
