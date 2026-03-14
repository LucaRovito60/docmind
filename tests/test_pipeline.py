import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Aggiungi il percorso principale per le importazioni
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.document_parser import DocumentParser
from agents.ingester import IngesterAgent
from agents.retriever import RetrieverAgent
from agents.analyst import AnalystAgent

class TestDocMindPipeline(unittest.TestCase):
    """
    Test suite offline per DocMind MVA.
    Esegue moking di ChromaDB e LM Studio per garantire
    validazione logica della catena senza dipendenze hardware attive.
    """

    def setUp(self):
        # Setup Mock per Vector Store
        self.mock_vector_store = MagicMock()
        self.mock_vector_store.similarity_search.return_value = [
            {"id": "doc_1", "document": "Il server DNS locale ha IP 192.168.1.50.", "metadata": {"source": "rete.txt"}, "score": 0.95}
        ]
        
        # Setup Mock per LLM
        self.mock_llm = MagicMock()
        self.mock_llm.is_available.return_value = True
        self.mock_llm.generate_completion.return_value = "In base ai documenti forniti, l'IP del DNS locale è 192.168.1.50."

    @patch('core.document_parser.os.path.exists')
    def test_parser_chunking(self, mock_exists):
        """Test che assicura che il parser crei la struttura chunkata correttamente."""
        mock_exists.return_value = True
        parser = DocumentParser(chunk_size=100, chunk_overlap=10)
        
        # Inietto file txt bypasso logica loader LangChain usando un mock
        with patch('core.document_parser.TextLoader') as mock_loader:
            mock_doc = MagicMock()
            mock_doc.page_content = "Questo è un testo di prova progettato per verificare che la pipeline di ingestione e chunking lo spezzi. " * 3
            mock_doc.metadata = {"source": "fake.txt"}
            
            mock_loader_instance = mock_loader.return_value
            mock_loader_instance.load.return_value = [mock_doc]
            
            chunks = parser.parse_document("fake.txt")
            
            self.assertTrue(len(chunks) > 1, "Il testo lungo non è stato chunkato")
            self.assertIn("text", chunks[0])
            self.assertIn("metadata", chunks[0])
            self.assertEqual(chunks[0]["metadata"]["source"], "fake.txt")

    @patch('agents.ingester.os.path.exists')
    def test_ingester_agent(self, mock_exists):
        """Test del flusso Ingester -> DB"""
        mock_exists.return_value = True
        
        mock_parser = MagicMock()
        mock_parser.parse_document.return_value = [
            {"text": "Chunk 1", "metadata": {"source": "test.pdf"}},
            {"text": "Chunk 2", "metadata": {"source": "test.pdf"}}
        ]
        
        ingester = IngesterAgent(vector_store=self.mock_vector_store, document_parser=mock_parser)
        success = ingester.ingest_file("test.pdf")
        
        self.assertTrue(success)
        self.mock_vector_store.upsert_chunks.assert_called_once()
        
        args, kwargs = self.mock_vector_store.upsert_chunks.call_args
        self.assertEqual(len(kwargs['texts']), 2)
        self.assertTrue(kwargs['ids'][0].startswith("test.pdf"))

    def test_retriever_agent(self):
        """Test Retriever Agent fetch."""
        retriever = RetrieverAgent(vector_store=self.mock_vector_store)
        risultati = retriever.retrieve("Qual è l'IP del DNS?", top_k=1)
        
        self.mock_vector_store.similarity_search.assert_called_once_with(
            query_text="Qual è l'IP del DNS?", n_results=1, where_filter=None
        )
        self.assertEqual(len(risultati), 1)
        self.assertEqual(risultati[0]["document"], "Il server DNS locale ha IP 192.168.1.50.")

    def test_analyst_agent(self):
        """Test Formattazione prompt RAG e query finale in Analyst."""
        analyst = AnalystAgent(llm_client=self.mock_llm)
        
        chunks_mocked = [
            {"document": "testo di prova", "metadata": {"source": "file.pdf"}, "score": 0.88}
        ]
        
        risposta = analyst.analyze_and_answer("Genera test", retrieved_chunks=chunks_mocked)
        
        # Verifica che habbia scartato il DB vuoto e formattato il prompt
        args, kwargs = self.mock_llm.generate_completion.call_args
        mensaggi = kwargs["messages"]
        
        self.assertEqual(mensaggi[0]["role"], "system")
        self.assertIn("[Fonte 1]: Dal file 'file.pdf'", mensaggi[1]["content"])
        self.assertEqual(risposta, "In base ai documenti forniti, l'IP del DNS locale è 192.168.1.50.")

if __name__ == '__main__':
    unittest.main()
