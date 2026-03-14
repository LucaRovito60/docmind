import logging
from typing import List, Dict, Any, Optional
from core.llm_client import LMStudioClient

logger = logging.getLogger(__name__)

class AnalystAgent:
    """
    🔴 Agent 3 - ANALYST
    Dato un contesto (frammenti recupertati e formattati) e la query dell'utente,
    genera la risposta analitica sfruttando LLM Studio Locale e cita esplicitamente i documenti.
    """
    
    # Prompting per LLaMA 3.x
    # Definisce le regole chiare: rispondi sempre e solo in Italiano, usa i chunk.
    SYSTEM_PROMPT = """Sei DocMind Analyst, un assistente AI specializzato nello studio di documenti aziendali.
Ti verranno forniti frammenti di testo (esatti estratti dai documenti) per rispondere a una domanda.
Regole Tassative:
1. Usa SOLO le informazioni date dai Documenti Forniti. Se non c'è risposta nel testo, dillo esplicitamente. Non inventare.
2. Rispondi SEMPRE in Italiano.
3. Se possibile, formatta in Markdown e inserisci liste o bullet point.
4. Ogni volta che introduci o usi un'informazione specifica, cita la [Fonte]."""

    def __init__(self, llm_client: Optional[LMStudioClient] = None):
        """
        Inizializza l'agente Analyst.
        
        Args:
            llm_client (LMStudioClient): client connesso a LM locale. Creerà default se vuoto.
        """
        self.llm = llm_client if llm_client else LMStudioClient()
        logger.info("Agent 3 (Analyst) - Inizializzato.")

    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Formatta raw dictionaries di Chroma in stringe leggibili strutturate 
        per l'iniezione nel prompt del LLM.
        """
        if not retrieved_chunks:
            return "Nessun documento fornito in contesto."
            
        formatted_text = "--- DOCUMENTI FORNITI ---\n"
        
        for idx, chunk in enumerate(retrieved_chunks):
            source = chunk.get("metadata", {}).get("source", "Ignoto")
            score = chunk.get("score", 0.0)
            text = chunk.get("document", "").strip()
            
            # Formattiamo chiari recinti:
            formatted_text += f"\n[Fonte {idx+1}]: Dal file '{source}' (Confidenza Semantica: {score:.2f})\n"
            formatted_text += f"Testo: {text}\n"
            formatted_text += "-------------------------\n"
            
        return formatted_text

    def analyze_and_answer(self, user_query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Passa a LLaMA la query unita ai chunk presi dal DB e ottiene la risposta.
        
        Args:
            user_query (str): La richiesta dell'utente
            retrieved_chunks: Documenti inquinati ottenuti dal Retriver.
            
        Returns:
            str: Il testo finale analizzato e generato.
        """
        if not self.llm.is_available():
            logger.error("Analyst fallito. LM Studio è irraggiungibile.")
            return "⚠️ Impossibile comunicare con LLM locale. Assicurati che LM Studio sia in esecuzione (su localhost:1234) e che il modello LLaMA sia caricato."
            
        # 1. Costruzione RAG Context
        context = self.format_context(retrieved_chunks)
        
        # 2. Struttura dei Message Array stile OpenAI
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Ecco i frammenti dei documenti dai quali puoi attingere:\n\n{context}\n\nAlla luce di questi documenti, rispondi alla seguente domanda dell'utente:\nDomanda: {user_query}\nRisposta:"}
        ]
        
        logger.info(f"Agent 3 Analyst: Esecuzione di inference locale su LM Studio per query '{user_query}'...")
        
        # 3. Request completion
        answer = self.llm.generate_completion(messages=messages, temperature=0.1, max_tokens=1500)
        
        if not answer:
            return "⚠️ Errore di generazione temporaneo. LM Studio locale non ha risposto correttamente."
            
        return answer.strip()
