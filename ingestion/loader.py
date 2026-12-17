import json
from pathlib import Path
from typing import List, Union
from models.schemas import Document
from utils.logging import get_logger

logger = get_logger(__name__)

class DocumentLoader:
    """Loads raw medical documents from JSON or text files into Document schema objects."""

    def load_json(self, file_path: Union[str, Path]) -> List[Document]:
        """Loads documents from a JSON array file."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"JSON data file not found: {path}")
            return []
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            for item in data:
                doc = Document(
                    id=str(item.get("id", f"doc_{len(documents)+1}")),
                    title=item.get("title", "Untitled Medical Article"),
                    content=item.get("content", ""),
                    source=item.get("source", "Medical Reference"),
                    topic=item.get("topic", "General Health"),
                    metadata=item.get("metadata", {})
                )
                documents.append(doc)
            logger.info(f"Successfully loaded {len(documents)} documents from {path.name}")
            return documents
        except Exception as e:
            logger.error(f"Error loading JSON document from {path}: {str(e)}")
            return []

    def load_directory(self, dir_path: Union[str, Path]) -> List[Document]:
        """Loads all JSON files from a specified directory."""
        path = Path(dir_path)
        all_docs = []
        if not path.exists():
            logger.warning(f"Directory {path} does not exist.")
            return all_docs

        for json_file in path.glob("*.json"):
            docs = self.load_json(json_file)
            all_docs.extend(docs)
        
        logger.info(f"Loaded total {len(all_docs)} raw documents from directory {path}")
        return all_docs
