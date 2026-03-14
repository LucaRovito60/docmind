import logging
from openai import OpenAI
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

class LMStudioClient:
    """
    Client OpenAI-compatible wrapper per comunicare con il server locale
    LM Studio (default: http://localhost:1234/v1).
    """
    
    def __init__(self, base_url: str = "http://localhost:1234/v1", api_key: str = "lm-studio"):
        """
        Inizializza il client verso LM Studio.
        
        Args:
            base_url (str): L'URL esposto dal server locale MStudio.
            api_key (str): Non necessaria realmente, ma openai la richiede.
        """
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.base_url = base_url
    
    def is_available(self) -> bool:
        """
        Verifica rapidamente e brutalmente se LM studio risponde, listando i modelli.
        
        Returns:
            bool: True se connesso e online, altrimenti False.
        """
        try:
            self.client.models.list()
            return True
        except Exception as e:
            logger.warning(f"LM Studio non raggiungibile su {self.base_url}. Errore: {str(e)}")
            return False

    def generate_completion(self, messages: List[Dict[str, str]], temperature: float = 0.7, max_tokens: int = 1000) -> Optional[str]:
        """
        Richiede a LM Studio una completion testuale basata su formato chat.
        
        Args:
            messages (List[dict]): Array in formato {"role": "...", "content": "..."}
            temperature (float): Valore deterministico (0) o creativo (1)
            max_tokens (int): Max token in output.
            
        Returns:
            str o None: Risposta raw dal LLM
        """
        try:
            response = self.client.chat.completions.create(
                model="local-model", # In LM studio questo param di solito viene ignorato in endpoint locale catch-all
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Errore durante la generazione della completion LLM locale: {str(e)}")
            return None
