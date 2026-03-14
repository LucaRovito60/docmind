import logging
import json
from typing import Dict, Any, List

from core.llm_client import LMStudioClient

logger = logging.getLogger(__name__)

class OrchestratorAgent:
    """
    🔵 Agent 0 - ORCHESTRATOR
    Responsabile del routing delle richieste verso gli agenti specifici.
    In MVP (Milestone 3) usa LLaMA 3.1 locale.
    Decide tra:
    - SIMPLE (domanda diretta -> Retrieval + Analysis)
    - COMPLEX (domanda multi-step / ragionamento complesso)
    - REPORT (richiesta di recap / riassunto aggregato -> Agent 4)
    """

    def __init__(self, llm_client: LMStudioClient):
        self.llm_client = llm_client
        logger.info("Agent 0 (Orchestrator) - Inizializzato (LLaMA 3.1 Routing).")

    def analyze_intent(self, user_query: str) -> Dict[str, Any]:
        """
        Interroga il modello per stabilire il tipo di query e la strategia d'azione.
        
        Args:
            user_query (str): L'input raw dell'utente
            
        Returns:
            Dict: {"route": "SIMPLE"|"COMPLEX"|"REPORT", "reasoning": "Spiegazione"}
        """
        system_prompt = (
            "Sei l'Orchestratore di un sistema documentale (DocMind).\n"
            "Il tuo unico compito è leggere la richiesta dell'utente e classificarla in UNA delle seguenti tre categorie.\n"
            "NON DEVI RISPONDERE ALLA DOMANDA, devi solo fornire il routing in formato JSON.\n\n"
            "CATEGORIE PERMESSE:\n"
            "1. 'SIMPLE': per domande dirette, ricerca di fatti, concetti o informazioni recuperabili in un solo passaggio d'analisi.\n"
            "2. 'COMPLEX': per richieste che richiedono astrazione, calcoli, incroci multi-documento particolari o ragionamenti a catena.\n"
            "3. 'REPORT': per richieste che contengono parole come 'riassumi', 'riassunto', 'summarize', 'sintesi', 'report', 'FAQ', 'domande frequenti', 'panoramica generale', 'descrivi il documento'. Se l'utente vuole una visione d'insieme del documento, è sempre REPORT.\n\n"
            "Devi rispondere ESATTAMENTE e SOLO con un oggetto JSON valido con questa struttura:\n"
            "{\n"
            "  \"route\": \"UNA_TRA_LE_TRE_CATEGORIE\",\n"
            "  \"reasoning\": \"Breve spiegazione del perché hai scelto questa categoria\"\n"
            "}"
        )
        
        try:
            logger.info(f"Orchestrator: Analisi intent per '{user_query}'...")
            # Forziamo un formato json se il client lo permette, altrimenti estraiamo la substring JSON
            response_text = self.llm_client.generate_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                temperature=0.1 # Bassissima per massimizzare il determinismo e la forma JSON
            )
            
            # Pulizia per estrarre solo il JSON (LLaMA a volte aggiunge testo prima o dopo)
            start_idx = response_text.find("{")
            end_idx = response_text.rfind("}")
            
            if start_idx != -1 and end_idx != -1:
                json_str = response_text[start_idx:end_idx+1]
                routing_decision = json.loads(json_str)
                route = routing_decision.get("route", "SIMPLE").upper()
                
                # Fallback di sicurezza sui value consentiti
                if route not in ["SIMPLE", "COMPLEX", "REPORT"]:
                    route = "SIMPLE"
                    
                routing_decision["route"] = route
                logger.info(f"Orchestrator Intent: {route} (Reason: {routing_decision.get('reasoning', 'N/A')})")
                return routing_decision
            else:
                raise ValueError("JSON non trovato nella risposta dell'LLM")
                
        except Exception as e:
            logger.error(f"Orchestrator: Errore nel routing ({str(e)}). Fallback su SIMPLE.")
            return {"route": "SIMPLE", "reasoning": "Fallback causato da un errore nel parsing JSON."}
            
    def route_request(self, user_query: str) -> str:
        """
        Simula il routing vero e proprio (che andrà integrato in app.py).
        Per ora restituisce solo un piano d'azione sotto forma di stringa log.
        """
        decision = self.analyze_intent(user_query)
        route = decision["route"]
        reason = decision.get("reasoning", "")
        
        action_plan = f"[Agent 0 Routing] Strategia: {route}\n[Motivazione]: {reason}\n\n"
        
        if route == "SIMPLE":
            action_plan += "👉 AZIONE: Interrogare Agent 2 (Retriever) e Agent 3 (Analyst) direttamente."
        elif route == "COMPLEX":
            action_plan += "👉 AZIONE: Avvio loop di ragionamento (Thought-Action-Observation) per query multi-documento."
        elif route == "REPORT":
            action_plan += "👉 AZIONE: Interrogare intera collection e derivare all'Agent 4 (Reporter) per formattazione e sintesi."
            
        return action_plan
