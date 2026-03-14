import os
import logging
import uuid
from typing import List, Dict, Any, Optional
from core.document_parser import DocumentParser
from core.vector_store import VectorStore

logger = logging.getLogger(__name__)

class IngesterAgent:
    """
    🟢 Agent 1 - INGESTER
    Riceve un file locale dall'utente, estrae il partizionamento 
    e assicura la corretta memorizzazione in ChromaDB.
    """
    
    def __init__(self, vector_store: VectorStore, document_parser: Optional[DocumentParser] = None):
        """
        Inizializza l'agente Ingester.
        
        Args:
            vector_store (VectorStore): Riferimento globale al DB dove flushare i chunks.
            document_parser (DocumentParser): Se non fornito, viene creato con default 500/50.
        """
        self.vector_store = vector_store
        self.parser = document_parser if document_parser else DocumentParser()
        logger.info("Agent 1 (Ingester) - Inizializzato.")

    def ingest_file(self, file_path: str) -> bool:
        """
        Esegue la pipeline completa di ingestion di un SINGOLO file locale.
        
        Args:
            file_path (str): Il percorso fisico al file (es PDF/TXT) da mandare nel vettore.
            
        Returns:
            bool: True se completato con successo.
        """
        if not os.path.exists(file_path):
            logger.error(f"IngesterError: File {file_path} non trovato al path preposto.")
            return False
            
        filename = os.path.basename(file_path)
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        
        # Controllo dimensioni file
        if file_size_mb > 50:
            logger.error(f"IngesterError: Il file '{filename}' supera il limite massimo di 50MB ({file_size_mb:.2f}MB). Ingestione bloccata.")
            return False
        elif file_size_mb > 25:
            logger.warning(f"Attenzione: Il file '{filename}' è molto grande ({file_size_mb:.2f}MB). L'elaborazione potrebbe richiedere molta memoria e tempo.")
            
        logger.info(f"Richiesta ingestione avviata per file: '{filename}' ({file_size_mb:.2f}MB)")

        try:
            # Fase 1: Parsing
            chunks_data = self.parser.parse_document(file_path)
            
            if not chunks_data:
                logger.warning(f"Il documento '{filename}' sembra vuoto o non parsiabile.")
                return False
                
            # Fase 2: Preparazione batch dati per Chroma
            texts = [chunk["text"] for chunk in chunks_data]
            metadatas = [chunk["metadata"] for chunk in chunks_data]
            # ID Univoci: hash pseudocasuali consistenti o UUID. 
            # In questo caso un UUID accodato allo chunk index assicura zero conlitti e rintracciabilità.
            doc_id_prefix = str(uuid.uuid4())[:8]
            ids = [f"{filename}_{doc_id_prefix}_chunk_{i}" for i in range(len(chunks_data))]

            # Fase 3: Upsert nel database ottimizzato a lotti per MPS/Memoria
            batch_size = 50
            total_chunks = len(texts)
            logger.info(f"Invio massivo di {total_chunks} blocchi di testo dal Ingester -> VectorStore a lotti di {batch_size}...")
            
            for i in range(0, total_chunks, batch_size):
                batch_end = min(i + batch_size, total_chunks)
                logger.info(f"Processando batch da {i} a {batch_end}...")
                
                self.vector_store.upsert_chunks(
                    texts=texts[i:batch_end],
                    metadatas=metadatas[i:batch_end],
                    ids=ids[i:batch_end]
                )
            
            logger.info(f"Ingestione File Completata: {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Errore critico Ingester per il file {filename}: {str(e)}", exc_info=True)
            return False

