import asyncio
import os
import tempfile
from pathlib import Path
from typing import List

import requests
import validators
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredWordDocumentLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from app.api.service import is_document_processed, post_processed_document


class DocumentClient:
    SUPPORTED_EXTENSIONS = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.docx': Docx2txtLoader,
        '.doc': UnstructuredWordDocumentLoader,
    }

    def __init__(self):
        self.docs = []
        self.text_splitter = None
        self.vector_store = None

    def initialize(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
        )

        self.vector_store = PGVector(
            embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
            collection_name="user_docs",
            connection=config.DATABASE_URL
        )

    async def process_documents(self, documents_map, session_id):
        urls_to_process = []
        for doc_id, url in documents_map.items():
            if not await is_document_processed(session_id, doc_id):
                urls_to_process.append((doc_id, url))

        if not urls_to_process:
            print(f"All documents already processed for session {session_id}")
            return

        urls = [url for _, url in urls_to_process]
        validated_urls = self._validate_urls(urls)

        url_to_doc_id = {url: doc_id for doc_id, url in urls_to_process}

        docs = []
        successfully_processed = []

        for url in validated_urls:
            try:
                doc = await asyncio.to_thread(self._load_from_url, url)
                for d in doc:
                    d.metadata['session_id'] = session_id
                    d.metadata['document_id'] = url_to_doc_id[url]
                docs.extend(doc)
                successfully_processed.append((session_id, url_to_doc_id[url]))
            except Exception as e:
                print(f"Failed to load {url[:100]}...: {str(e)}")
                continue

        if docs:
            all_splits = self.text_splitter.split_documents(docs)
            await asyncio.to_thread(
                self.vector_store.add_documents,
                documents=all_splits
            )

            for session_id, doc_id in successfully_processed:
                try:
                    await post_processed_document(session_id, doc_id)
                except Exception as e:
                    print(f"Error marking document {doc_id} as processed: {e}")

    def _load_from_url(self, url: str) -> List[Document]:
        file_extension = self._get_file_extension(url)

        if file_extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {file_extension}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_path = tmp_file.name

            try:
                response = requests.get(url, stream=True, timeout=30)
                response.raise_for_status()

                for chunk in response.iter_content(chunk_size=8192):
                    tmp_file.write(chunk)

                tmp_file.flush()

                docs = self._load_from_path(tmp_path)

                for doc in docs:
                    doc.metadata['source_url'] = url

                return docs

            finally:
                try:
                    os.unlink(tmp_path)
                except:
                    pass

    def _load_from_path(self, file_path: str) -> List[Document]:
        file_extension = Path(file_path).suffix.lower()

        if file_extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {file_extension}")

        loader_class = self.SUPPORTED_EXTENSIONS[file_extension]
        loader = loader_class(file_path)

        return loader.load()

    def _get_file_extension(self, url: str) -> str:
        path = url.split('?')[0]
        extension = Path(path).suffix.lower()

        if extension in self.SUPPORTED_EXTENSIONS:
            return extension

        try:
            response = requests.head(url, timeout=10)
            content_type = response.headers.get('content-type', '').lower()

            content_type_map = {
                'application/pdf': '.pdf',
                'text/plain': '.txt',
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
                'application/msword': '.doc',
            }

            for ct, ext in content_type_map.items():
                if ct in content_type:
                    return ext
        except:
            pass

        raise ValueError(f"Could not determine file type from URL: {url}")

    def _validate_urls(self, urls):
        valid_urls = []
        for url in urls:
            if validators.url(url):
                valid_urls.append(url)
        return valid_urls


document_client = DocumentClient()