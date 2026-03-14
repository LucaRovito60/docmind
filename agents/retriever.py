import logging
from typing import List, Dict, Any, Optional
from core.vector_store import VectorStore
from rank_bm25 import BM25Okapi
logger = logging.getLogger(__name__)

class RetrieverAgent:
    """
    🟡 Agent 2 - RETRIEVER
    Si occupa di recuperare dal database i chunk testuali più rilevanti 
    per una data query fornita dall'utente.
    """
    
    def __init__(self, vector_store: VectorStore, alpha: float = 0.5):
        """
        Inizializza l'agente Retriever.
        
        Args:
            vector_store (VectorStore): Riferimento istanziato del DB locale.
            alpha (float): Peso per la ricerca semantica (1 - alpha per BM25). Default: 0.5
        """
        self.vector_store = vector_store
        self.alpha = alpha
        logger.info(f"Agent 2 (Retriever) - Inizializzato (Alpha: {self.alpha}).")

    def retrieve(self, query: str, top_k: int = 5, files_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Esegue la ricerca per vettori basata sulla query dell'utente.
        (Predisposto per il BM25 in Milestone 2)
        
        Args:
            query (str): La domanda dell'utente.
            top_k (int): Quanti frammenti restituire come contesto rilevante.
            files_filter (Optional[List[str]]): Se presente, restringe la ricerca a questi file.
            
        Returns:
            List[Dict]: Chunk formattati col loro metadata sorgente.
        """
        if not query or not query.strip():
            logger.warning("Query vuota passata al Retriever. Annullata.")
            return []
            
        logger.info(f"Retriever - Ricerca IBRIDA in corso per: '{query}'")
        
        # Filtro where opzionale da ChromaDB
        where_cond = None
        if files_filter and len(files_filter) > 0:
            if len(files_filter) == 1:
                where_cond = {"source": files_filter[0]}
            else:
                where_cond = {"source": {"$in": files_filter}}
                
        try:
            # 1. Ricerca Semantica (ChromaDB)
            # Chiediamo più risultati di top_k per avere un buon bacino di intersezione
            semantic_results = self.vector_store.similarity_search(
                query_text=query,
                n_results=max(top_k * 3, 10),
                where_filter=where_cond
            )
            
            # 2. Ricerca Lessicale (BM25)
            # Otteniamo tutti i documenti associati (o i filtrati) per fare il BM25 in memory.
            # In scala si dovrebbe usare un vero motore ES, ma per locale va bene.
            all_docs_data = self.vector_store.collection.get(where=where_cond)
            
            if not all_docs_data["documents"] or not semantic_results:
                return semantic_results
                
            docs_texts = all_docs_data["documents"]
            docs_ids = all_docs_data["ids"]
            docs_metas = all_docs_data["metadatas"]
            
            tokenized_corpus = [doc.lower().split() for doc in docs_texts]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = query.lower().split()
            bm25_scores = bm25.get_scores(tokenized_query)
            
            # Normalizziamo scores BM25 [0, 1] per poterli combinare
            max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
            norm_bm25_scores = [score / max_bm25 for score in bm25_scores]
            
            # Mappa ID -> BM25 Score per accesso veloce O(1)
            bm25_map = {doc_id: score for doc_id, score in zip(docs_ids, norm_bm25_scores)}
            
            # 3. Weighted Fusion
            hybrid_results = []
            for sem_res in semantic_results:
                doc_id = sem_res["id"]
                semantic_score = sem_res.get("score", 0.0)
                # Recupera score BM25 (0 se per caso non c'è, anche se dovrebbe)
                bm25_score = bm25_map.get(doc_id, 0.0)
                
                # Formula Hybrid [0.5 * Semantica + 0.5 * BM25]
                hybrid_score = (self.alpha * semantic_score) + ((1 - self.alpha) * bm25_score)
                
                # Creiamo il dict unificato
                hybrid_results.append({
                    "id": doc_id,
                    "document": sem_res["document"],
                    "metadata": sem_res["metadata"],
                    "semantic_score": semantic_score,
                    "bm25_score": bm25_score,
                    "score": hybrid_score
                })
            
            # Riordina in base al punteggio ibrido decrescente
            hybrid_results.sort(key=lambda x: x["score"], reverse=True)
            
            final_results = hybrid_results[:top_k]
            logger.info(f"Retriever - Fusione ibrida completata. Ritorno i top {len(final_results)} chunks.")
            return final_results
            
        except Exception as e:
            logger.error(f"Errore durante retrieval ibrido: {str(e)}")
            return []
