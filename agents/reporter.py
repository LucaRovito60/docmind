import logging
from typing import Dict, Any

from core.llm_client import LMStudioClient

logger = logging.getLogger(__name__)

class ReporterAgent:
    """
    🟣 Agent 4 - REPORTER
    Responsabile di redigere report strutturati in Markdown, 
    riassunti esecutivi e generare FAQ sulla base di ampi contesti documentali.
    Utilizza LLaMA 3.1 locale.
    """

    def __init__(self, llm_client: LMStudioClient):
        self.llm_client = llm_client
        logger.info("Agent 4 (Reporter) - Inizializzato (LLaMA 3.1).")

    def generate_executive_summary(self, context_text: str) -> str:
        """
        Genera un riassunto esecutivo conciso del testo fornito.
        
        Args:
            context_text (str): Il testo base da riassumere.
            
        Returns:
            str: Il riassunto generato.
        """
        system_prompt = (
            "Sei un assistente analista esperto."
            "Il tuo compito è scrivere un riassunto esecutivo (Executive Summary) del testo che ti viene fornito.\n"
            "REGOLE RIGIDE:\n"
            "- DEVE essere lungo AL MASSIMO 150 parole.\n"
            "- Evidenzia solo i punti chiave, le conclusioni principali e le entità più importanti.\n"
            "- Usa un tono professionale e oggettivo."
        )
        
        try:
            logger.info("Reporter: Generazione Executive Summary in corso...")
            response = self.llm_client.generate_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Testo:\n{context_text}\n\nScrivi il riassunto esecutivo:"}
                ],
                temperature=0.3
            )
            return response.strip() if response else "Errore: Nessuna risposta generata dall'LLM locale."
        except Exception as e:
            logger.error(f"Errore nella generazione del riassunto: {str(e)}")
            return "Errore durante la generazione del riassunto."

    def generate_faqs(self, context_text: str) -> str:
        """
        Genera un elenco di Domande Frequenti (FAQ) basate sul testo fornito.
        
        Args:
            context_text (str): Il testo base da analizzare.
            
        Returns:
            str: Le FAQ in formato Markdown.
        """
        system_prompt = (
            "Sei un esperto creatore di documentazione tecnica e informativa."
            "Il tuo compito è estrarre una lista di Domande Frequenti (FAQ) dal testo fornito.\n"
            "REGOLE RIGIDE:\n"
            "- Devi generare ALMENO 5 domande con relative risposte.\n"
            "- Formatta l'output rigorosamente in Markdown, usando '### Q: ...' per la domanda e 'A: ...' per la risposta.\n"
            "- Le domande devono coprire gli argomenti più rilevanti e i dettagli critici del testo."
        )
        
        try:
            logger.info("Reporter: Generazione FAQ in corso...")
            response = self.llm_client.generate_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Testo:\n{context_text}\n\nGenera le FAQ:"}
                ],
                temperature=0.4
            )
            return response.strip() if response else "Errore: Nessuna FAQ generata dall'LLM locale."
        except Exception as e:
            logger.error(f"Errore nella generazione delle FAQ: {str(e)}")
            return "Errore durante la generazione delle FAQ."

    def create_full_report(self, title: str, context_text: str) -> str:
        """
        Orchestra la creazione di un report completo aggregando summary e FAQ.
        
        Args:
            title (str): Il titolo del documento o dell'argomento.
            context_text (str): Il testo completo da elaborare.
            
        Returns:
            str: Il report finale completo formattato in Markdown.
        """
        logger.info(f"Reporter: Creazione Full Report per '{title}' avviata.")
        
        summary = self.generate_executive_summary(context_text)
        faqs = self.generate_faqs(context_text)
        
        report = f"# REPORT: {title}\n\n"
        report += "## 📑 Executive Summary\n"
        report += summary + "\n\n"
        report += "---\n\n"
        report += "## ❓ Domande Frequenti (FAQ)\n"
        report += faqs + "\n"
        
        logger.info("Reporter: Report completo generato con successo.")
        return report
