#!/usr/bin/env python3
"""
Semantic Search Engine for Twitter API v2 Postman Documentation
Uses TF-IDF and BM25 algorithms for semantic similarity search.
"""

import json
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
from dataclasses import dataclass
import os
import re
from collections import Counter
import math

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("Installing required packages...")
    os.system("pip install scikit-learn numpy -q")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocumentChunk:
    """Represents a single chunk of documentation"""
    chunk_id: str
    text: str
    source: str  # e.g., "request_name", "field_description", etc.
    metadata: Dict[str, Any]


class BM25:
    """BM25 (Best Matching 25) algorithm for semantic ranking"""
    
    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 with a corpus.
        
        Args:
            corpus: List of documents
            k1: Controls term frequency saturation point
            b: Controls how much effect document length has on relevance
        """
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.avgdl = sum(len(doc.split()) for doc in corpus) / len(corpus)
        
        # Build vocabulary and document frequencies
        self.vocab = set()
        self.idf = {}
        self.doc_freqs = []
        
        for doc in corpus:
            tokens = doc.lower().split()
            self.vocab.update(tokens)
            freqs = Counter(tokens)
            self.doc_freqs.append(freqs)
        
        # Calculate IDF
        n_docs = len(corpus)
        for term in self.vocab:
            n_containing = sum(1 for freqs in self.doc_freqs if term in freqs)
            self.idf[term] = math.log((n_docs - n_containing + 0.5) / (n_containing + 0.5) + 1)
    
    def score(self, query: str, doc_id: int) -> float:
        """Score a document for a given query."""
        query_tokens = query.lower().split()
        doc_len = sum(self.doc_freqs[doc_id].values())
        score = 0.0
        
        for token in query_tokens:
            if token not in self.vocab:
                continue
            
            freq = self.doc_freqs[doc_id].get(token, 0)
            idf = self.idf[token]
            numerator = idf * (self.k1 + 1) * freq
            denominator = self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl)) + freq
            score += numerator / denominator
        
        return score


class SemanticSearchEngine:
    """Semantic search engine for API documentation"""
    
    def __init__(self, use_tfidf: bool = True):
        """
        Initialize the search engine.
        
        Args:
            use_tfidf: Use TF-IDF if True, BM25 if False
        """
        self.use_tfidf = use_tfidf
        self.chunks: List[DocumentChunk] = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self.bm25 = None
        self.chunk_index: Dict[int, DocumentChunk] = {}
        
    def _preprocess_text(self, text: str) -> str:
        """Simple text preprocessing."""
        # Remove URLs
        text = re.sub(r'https?://\S+', '', text)
        # Remove HTML/markdown tags
        text = re.sub(r'[*_`\[\]{}()<>]', ' ', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
        
    def chunk_postman_collection(self, json_path: str) -> List[DocumentChunk]:
        """
        Parse Postman collection and create intelligent chunks.
        
        Args:
            json_path: Path to the Postman collection JSON file
            
        Returns:
            List of DocumentChunk objects
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            collection = json.load(f)
        
        chunks = []
        chunk_counter = 0
        
        # 1. Add collection-level description
        if collection.get('info', {}).get('description'):
            desc = collection['info']['description']
            desc = self._preprocess_text(desc)
            chunks.append(DocumentChunk(
                chunk_id=f"collection_desc_{chunk_counter}",
                text=desc,
                source="collection_description",
                metadata={"name": collection['info'].get('name', 'Twitter API v2')}
            ))
            chunk_counter += 1
        
        # 2. Process items (folders and requests)
        def process_item(item: Dict, parent_name: str = ""):
            nonlocal chunk_counter
            
            item_name = item.get('name', '')
            full_name = f"{parent_name}/{item_name}" if parent_name else item_name
            
            # If this item has subitems (folder), recurse
            if 'item' in item and isinstance(item['item'], list):
                for subitem in item['item']:
                    process_item(subitem, full_name)
            
            # If this item is a request
            if 'request' in item:
                request = item['request']
                
                # Extract request details
                method = request.get('method', 'GET')
                url_data = request.get('url', {})
                
                # Build URL string
                if isinstance(url_data, dict):
                    raw_url = url_data.get('raw', '')
                    if not raw_url and 'host' in url_data:
                        protocol = url_data.get('protocol', 'https')
                        host = '.'.join(url_data.get('host', []))
                        path = '/'.join(url_data.get('path', []))
                        raw_url = f"{protocol}://{host}/{path}"
                else:
                    raw_url = str(url_data)
                
                # Main request chunk - combining method, URL, name, and description
                request_text_parts = [method, raw_url, item_name]
                if item.get('request', {}).get('description'):
                    request_text_parts.append(item['request']['description'])
                
                request_text = '\n'.join(request_text_parts)
                request_text = self._preprocess_text(request_text)
                
                chunks.append(DocumentChunk(
                    chunk_id=f"request_{chunk_counter}",
                    text=request_text,
                    source="api_request",
                    metadata={
                        "method": method,
                        "url": raw_url,
                        "endpoint_name": item_name,
                        "path": full_name
                    }
                ))
                chunk_counter += 1
                
                # Process query parameters - these are critical for semantic search
                if isinstance(url_data, dict) and 'query' in url_data:
                    for param in url_data.get('query', []):
                        if param.get('key'):
                            param_text_parts = [f"Parameter: {param['key']}"]
                            if param.get('description'):
                                param_text_parts.append(param['description'])
                            
                            param_text = '\n'.join(param_text_parts)
                            param_text = self._preprocess_text(param_text)
                            
                            chunks.append(DocumentChunk(
                                chunk_id=f"param_{chunk_counter}",
                                text=param_text,
                                source="parameter",
                                metadata={
                                    "parameter_name": param['key'],
                                    "endpoint_name": item_name,
                                    "method": method,
                                    "disabled": param.get('disabled', False)
                                }
                            ))
                            chunk_counter += 1
                
                # Process URL variables (path parameters)
                if isinstance(url_data, dict) and 'variable' in url_data:
                    for var in url_data.get('variable', []):
                        if var.get('key'):
                            var_text_parts = [f"URL Variable: {var['key']}"]
                            if var.get('description'):
                                var_text_parts.append(var['description'])
                            
                            var_text = '\n'.join(var_text_parts)
                            var_text = self._preprocess_text(var_text)
                            
                            chunks.append(DocumentChunk(
                                chunk_id=f"var_{chunk_counter}",
                                text=var_text,
                                source="url_variable",
                                metadata={
                                    "variable_name": var['key'],
                                    "endpoint_name": item_name
                                }
                            ))
                            chunk_counter += 1
                
                # Process body if present
                if request.get('body'):
                    body = request['body']
                    if body.get('description'):
                        body_text = self._preprocess_text(body['description'])
                        chunks.append(DocumentChunk(
                            chunk_id=f"body_{chunk_counter}",
                            text=f"Request Body {body_text}",
                            source="request_body",
                            metadata={"endpoint_name": item_name}
                        ))
                        chunk_counter += 1
        
        # Process all items in the collection
        if 'item' in collection:
            for item in collection['item']:
                process_item(item)
        
        self.chunks = chunks
        return chunks
    
    def build_index(self) -> None:
        """Create embeddings for all chunks and build the vector index."""
        if not self.chunks:
            raise ValueError("No chunks available. Call chunk_postman_collection first.")
        
        texts = [chunk.text for chunk in self.chunks]
        
        if self.use_tfidf:
            print(f"Building TF-IDF index for {len(texts)} chunks...", file=sys.stderr)
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                min_df=1,
                max_df=0.9,
                ngram_range=(1, 2),
                stop_words='english'
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        else:
            print(f"Building BM25 index for {len(texts)} chunks...", file=sys.stderr)
            self.bm25 = BM25(texts)
        
        self.chunk_index = {i: chunk for i, chunk in enumerate(self.chunks)}
        print(f"Index built with {len(self.chunks)} chunks", file=sys.stderr)
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """
        Search for relevant chunks using semantic similarity.
        
        Args:
            query: Search query string
            top_k: Number of top results to return
            
        Returns:
            List of (DocumentChunk, similarity_score) tuples, sorted by relevance
        """
        if self.use_tfidf:
            return self._search_tfidf(query, top_k)
        else:
            return self._search_bm25(query, top_k)
    
    def _search_tfidf(self, query: str, top_k: int) -> List[Tuple[DocumentChunk, float]]:
        """Search using TF-IDF similarity."""
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("Index not built. Call build_index first.")
        
        query = self._preprocess_text(query)
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return results with scores, filtering out zero scores
        results = [
            (self.chunk_index[idx], float(scores[idx]))
            for idx in top_indices
            if scores[idx] > 0.0
        ]
        
        return results
    
    def _search_bm25(self, query: str, top_k: int) -> List[Tuple[DocumentChunk, float]]:
        """Search using BM25 similarity."""
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index first.")
        
        query = self._preprocess_text(query)
        scores = [self.bm25.score(query, i) for i in range(len(self.chunks))]
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return results with scores, filtering out zero scores
        results = [
            (self.chunk_index[idx], float(scores[idx]))
            for idx in top_indices
            if scores[idx] > 0.0
        ]
        
        return results
    
    def results_to_json(self, results: List[Tuple[DocumentChunk, float]]) -> str:
        """Convert search results to JSON format."""
        output = {
            "results": [
                {
                    "rank": i + 1,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text[:500],  # Truncate for readability
                    "source": chunk.source,
                    "similarity_score": round(score, 4),
                    "metadata": chunk.metadata
                }
                for i, (chunk, score) in enumerate(results)
            ]
        }
        return json.dumps(output, indent=2)


def main():
    """Main entry point for the semantic search CLI."""
    parser = argparse.ArgumentParser(
        description="Semantic search over Twitter API v2 Postman documentation"
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top results to return (default: 5)"
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="Twitter API v2.postman_collection.json",
        help="Path to Postman collection JSON file"
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["tfidf", "bm25"],
        default="tfidf",
        help="Search algorithm to use (default: tfidf)"
    )
    
    args = parser.parse_args()
    
    # Resolve collection path
    collection_path = args.collection
    if not Path(collection_path).exists():
        # Try in current directory
        script_dir = Path(__file__).parent
        collection_path = script_dir / args.collection
    
    if not Path(collection_path).exists():
        print(f"Error: Collection file not found: {collection_path}", file=sys.stderr)
        sys.exit(1)
    
    # Initialize and run search
    use_tfidf = args.algorithm == "tfidf"
    engine = SemanticSearchEngine(use_tfidf=use_tfidf)
    print(f"Loading Postman collection from {collection_path}...", file=sys.stderr)
    engine.chunk_postman_collection(str(collection_path))
    engine.build_index()
    
    print(f"Searching for: '{args.query}'", file=sys.stderr)
    results = engine.search(args.query, top_k=args.top_k)
    
    # Output JSON to stdout
    print(engine.results_to_json(results))


if __name__ == "__main__":
    main()
