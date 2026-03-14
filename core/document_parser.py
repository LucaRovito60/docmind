import os
import logging
import docx
from typing import List, Dict, Any
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

class DocumentParser:
    """
    Gestisce il caricamento e il partizionamento (chunking) dei documenti supportati.
    Utilizza PyMuPDF per PDF veloci, python-docx per DOCX e librerie base per TXT.
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Inizializza le impostazioni di partizionamento testi.
        
        Args:
            chunk_size (int): Numero massimo di token/caratteri per chunk.
            chunk_overlap (int): Token sovrapposti per preservare il contesto ai bordi.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # RecursiveCharacterTextSplitter cerca di spezzare il testo nei punti giusti (paragrafi, frasi, parole)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            is_separator_regex=False
        )

    def parse_document(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Determina l'estensione, estrae il testo, applica pulizia base 
        e ne restituisce i chunk testuali assieme ai metadati.
        
        Args:
            file_path (str): Il percorso del documento da scansionare.
            
        Returns:
            List[Dict]: Lista di dizionari con chiavi `text` e `metadata`
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File non trovato: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        filename = os.path.basename(file_path)
        
        logger.info(f"Avvio parsing file: {filename} di tipo {ext}")
        docs = []

        try:
            if ext == ".pdf":
                loader = PyMuPDFLoader(file_path)
                docs = loader.load()
            elif ext == ".txt":
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()
            elif ext == ".docx":
                # Supporto nativo DOCX tramite python-docx (Milestone 2)
                doc = docx.Document(file_path)
                testo_completo = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
                docs = [Document(page_content=testo_completo, metadata={"source": file_path})]
            else:
                raise ValueError(f"Formato file non supportato: {ext}")
            
            # Split nei chunk
            chunked_docs = self.text_splitter.split_documents(docs)
            
            # Arricchimento dei metadata
            results = []
            for i, chunk in enumerate(chunked_docs):
                # Pulizia base testo (rimozione doppi/tripli a capo e strip)
                clean_text = chunk.page_content.strip()
                clean_text = " ".join(clean_text.split()) # normalizza multi-spazi
                
                if not clean_text:
                    continue  # Salta chunk vuoti (es. pagine bianche ripulite)
                
                # Prepara i metadati da salvare in ChromaDB
                metadata = chunk.metadata.copy() if chunk.metadata else {}
                metadata["source"] = filename # sovrascrive il source absolute path
                metadata["chunk_index"] = i
                
                # Assicuriamoci che i field di metadati complessi non creino fastidio a Chroma (Chroma vuole string, int, float, bool)
                cleaned_metadata = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
                
                results.append({
                    "text": clean_text,
                    "metadata": cleaned_metadata
                })
                
            logger.info(f"Parsing concluso: {len(results)} chunks generati per {filename}")
            return results

        except Exception as e:
            logger.error(f"Errore durante il parsing del div {filename}: {str(e)}")
            raise e
