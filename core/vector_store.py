import os
# Disabilita esplicitamente la telemetria di ChromaDB prima dell'import
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import sys
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.api import ClientAPI
from chromadb.utils import embedding_functions
import torch

logger = logging.getLogger(__name__)

def get_device() -> str:
    """Rileva il device ottimale: mps > cuda > cpu"""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"

# Risolve base_dir come cartella 'docmind/'
DEFAULT_PERSIST_DIR = str(Path(__file__).parent.parent / "data" / "chroma_db")

class VectorStore:
    """
    Wrapper per ChromaDB che gestisce la persistenza e le query vettoriali.
    Utilizza sentence-transformers internamente (configurabile).
    """
    
    def __init__(self, persist_directory: str = DEFAULT_PERSIST_DIR, collection_name: str = "docmind_docs"):
        """
        Inizializza la connessione al database locale Chroma.
        
        Args:
            persist_directory (str): Path in cui salvare il DB su disco.
            collection_name (str): Nome della collezione vettoriale primaria.
        """
        # Assicura che la directory esista
        os.makedirs(persist_directory, exist_ok=True)
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        try:
            # Inizializza client Chroma con persistenza su disco
            self.client: ClientAPI = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    is_persistent=True
                )
            )
            
            # Setup ottimizzato del device per embeddings (Apple Silicon, CUDA o CPU)
            device = get_device()
            logger.info(f"VectorStore - Embeddings device configurato: {device} ({'Apple Silicon' if device == 'mps' else 'Nvidia' if device == 'cuda' else 'Standard'})")
            
            emb_fn = embedding_functions.DefaultEmbeddingFunction()
            if hasattr(emb_fn, "models"):
                # DefaultEmbeddingFunction usa un field _model non esposto per il wrapper chromadb
                # Piuttosto passiamo custom SentenceTransformerEmbeddingFunction che supporta device nativamente
                pass
                
            self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2", 
                device=device
            )

            # Recupera o crea la collezione forzando l'embedding custom con MPS supportato
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"} # Usa similarità coseno
            )
            logger.info(f"VectorStore inzializzato su {persist_directory}. Collezione: {collection_name}")
        except Exception as e:
            logger.error(f"Errore durante l'inizializzazione di ChromaDB: {str(e)}")
            raise e

    def upsert_chunks(self, texts: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """
        Inserisce o aggiorna i chunk di testo nel Vector Store.
        
        Args:
            texts (List[str]): Lista di testi da embeddare e salvare.
            metadatas (List[Dict[str, Any]]): Metadati associati a ciascun chunk (es. file, pagina).
            ids (List[str]): ID univoci per ogni chunk.
        """
        if not texts:
            logger.warning("Richiesta di upsert con lista testi vuota. Ignorata.")
            return

        try:
            self.collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Salvati correttamente {len(texts)} chunks in ChromaDB.")
        except Exception as e:
            logger.error(f"Errore nell'upsert massivo in ChromaDB: {str(e)}")
            raise e

    def similarity_search(self, query_text: str, n_results: int = 5, where_filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Esegue la ricerca per vettori basata su un testo di query.
        
        Args:
            query_text (str): La query dell'utente.
            n_results (int): Numero massimo di documenti da ritornare (Top-K).
            where_filter (Optional[Dict]): Filtri metadati (es. {"source": "file.pdf"}).
            
        Returns:
            List[Dict]: Lista di tuple-like dictionary con chiavi 'id', 'document', 'metadata', 'score'.
        """
        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where_filter
            )
            
            # Formattazione per ritornare una lista piatta più leggibile al Retriever
            formatted_results = []
            if results["documents"] and len(results["documents"]) > 0:
                docs = results["documents"][0]
                metas = results["metadatas"][0] if results["metadatas"] else [{}] * len(docs)
                ids = results["ids"][0]
                distances = results["distances"][0] if results["distances"] else [0.0] * len(docs)
                
                for doc, meta, id_, dist in zip(docs, metas, ids, distances):
                    formatted_results.append({
                        "id": id_,
                        "document": doc,
                        "metadata": meta,
                        "score": 1.0 - dist # Per trasformare distanza L2/Cosine in uno Similarity Score [0,1]
                    })
            return formatted_results
        except Exception as e:
            logger.error(f"Errore durante similarity_search: {str(e)}")
            return []

    def get_all_indexed_files(self) -> List[str]:
        """
        Restituisce la lista di tutti i filename unici indicizzati.
        """
        try:
            # Per evitare caricamento massivo, si potrebbe interrogare diversamente, 
            # ma .get() su una collezione limitata o ritornando solo metadati è ok
            results = self.collection.get(include=["metadatas"])
            metadati = results.get("metadatas", [])
            sources = set()
            for meta in metadati:
                if meta and "source" in meta:
                    sources.add(meta["source"])
            return list(sources)
        except Exception as e:
            logger.error(f"Errore durante l'ottenimento dei file indicizzati: {str(e)}")
            return []

    def delete_document(self, filename: str):
        """
        Rimuove interamente tutti i chunk associati a un filename.
        
        Args:
            filename (str): Nome del file originale caricato (es: `documento.pdf`)
        """
        try:
            self.collection.delete(
                where={"source": filename}
            )
            logger.info(f"Documento '{filename}' rimosso con successo dal database.")
        except Exception as e:
            logger.error(f"Impossibile rimuovere il documento '{filename}': {str(e)}")
            raise e
