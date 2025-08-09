"""
RAG (Retrieval-Augmented Generation) Pipeline
This script implements a RAG pipeline that includes data loading, text preprocessing, vector store creation,
retrieval optimization, response generation using OpenAI, and evaluation using RAGAS and DeepEval.
"""


# Import necessary libraries
import os
import openai
from openai import OpenAI

from langchain.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

from ragas import evaluate
from ragas.metrics import (faithfulness, answer_relevancy, context_recall, context_precision)
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerCorrectnessMetric, AnswerRelevancyMetric, CoherenceMetric, SafetyMetric, HallucinationMetric, FaithfulnessMetric
from deepeval import evaluate as deepeval_evaluate

from dotenv import load_dotenv
load_dotenv(".env")

# Configure OpenAI API key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 1. Data Loading Functions
def load_pdf(directory_path):
    """
    Load multiple PDF documents from a directory using PyPDFLoader.
    
    Args:
        directory_path (str): Path to the directory containing PDF files.
        
    Returns:
        List[str]: A list containing the extracted text from all PDFs.
    """
    all_texts = []  # List to hold the extracted texts from all PDFs
    for filename in os.listdir(directory_path):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(directory_path, filename)
            with open(pdf_path, 'rb') as f:
                loader = PyPDFLoader(f)
                # Load and split the PDF into documents
                documents = loader.load_and_split()
                
                # Concatenate the text from each document into a single string (or you can keep documents separate)
                pdf_text = " ".join([doc.page_content for doc in documents])
                all_texts.append(pdf_text)
                print(f"Loaded PDF: {filename}")
    
    return all_texts

def load_web_content(urls):
    """
    Load web content from multiple URLs using WebBaseLoader.
    
    Args:
        urls (List[str]): A list of URLs to load web content from.
        
    Returns:
        List[str]: A list containing the extracted content from each URL.
    """
    all_documents = []  # List to hold the extracted content from all URLs
    for url in urls:
        loader = WebBaseLoader(url)
        documents = loader.load()
        
        # Extract content from the first document and append it to the result
        page_content = documents[0].page_content[:1000]  # Adjust the slice size if needed
        all_documents.append(page_content)
        print(f"Loaded content from: {url}")
    return all_documents

# 2. Text Preprocessing and Chunking
def preprocess_text(text, chunk_size=1000, overlap=200):
    """
    Chunk the text using RecursiveCharacterTextSplitter.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ","]
    )
    chunks = splitter.split_text(text)
    return chunks

# 3. Vector Store & Indexing with Chroma
def create_vector_store(documents, embedding_model="text-embedding-3-large"):
    """
    Create a Chroma vector store for efficient retrieval.
    """
    embeddings = OpenAIEmbeddings(model=embedding_model)

    # Define HNSW hyperparameters
    hnsw_params = {
        "M": 16,              # Number of neighbors to connect in each layer
        "ef_construction": 200,  # Tradeoff between index time and accuracy
        "ef_search": 200,       # Tradeoff between retrieval speed and accuracy
        "distance_metric": "cosine"  # Cosine similarity for text embeddings
    }

    # Create a Chroma vector store with HNSW index
    vector_store = Chroma.from_documents(
        documents, 
        embeddings, 
        index_type="HNSW",  # Ensure HNSW indexing is used
        index_params=hnsw_params  # Pass hyperparameters for HNSW
    )
    return vector_store

# 4. Retrieval Optimization - Reranking with GPT-4
def rerank_documents(query, vector_store, top_k=5):
    """
    Perform reranking using an LLM (GPT-4) to evaluate the relevance of the retrieved documents.
    """
    # Use the vector store for retrieval
    docs = vector_store.similarity_search(query, top_k=top_k)
    
    # Prepare prompt for GPT-4 to evaluate the relevance of each document
    def evaluate_document_relevance(doc, query):
        prompt = f"Given the following document, how relevant is it to the query? Rate from 1 to 10 (1 being irrelevant, 10 being highly relevant).\n\nDocument: {doc['text']}\n\nQuery: {query}\n\nRating:"
        response = client.responses.create(
            model="gpt-4",
            prompt=prompt,
            max_tokens=10
        )
        return int(response.output_text.strip())

    # Rank documents using GPT-4's relevance rating
    ranked_docs = sorted(docs, key=lambda doc: evaluate_document_relevance(doc, query), reverse=True)
    return ranked_docs

# 5. Response Generation using OpenAI
def generate_response(query, context):
    """
    Generate response using OpenAI model (GPT-4 or latest).
    """
    prompt = f"Given the following context, answer the query: {context}\n\nQuery: {query}"
    response = client.responses.create(
        model="gpt-4",
        prompt=prompt,
        max_tokens=200,
        temperature=0.1,
    )
    return response.output_text.strip()

# 6. Evaluation - RAGAS and DeepEval
def evaluate_response(query, generated_response, ground_truth, retrieved_contexts):
    """
    Evaluate the generated response using RAGAS and DeepEval frameworks.

    Args:
        query (str): The input query.
        generated_response (str): The response generated by the model.
        ground_truth (str): The expected or reference answer.
        retrieved_contexts (list): List of contexts retrieved by the RAG system.

    Returns:
        dict: A dictionary containing evaluation scores from both RAGAS and DeepEval.
    """
    # Prepare DeepEval test case
    test_case = LLMTestCase(
        input=query,
        actual_output=generated_response,
        retrieval_context=retrieved_contexts
    )

    # Define DeepEval metrics
    deepeval_metrics = [AnswerRelevancyMetric(), FaithfulnessMetric(), CoherenceMetric(), SafetyMetric(), HallucinationMetric()]

    # Evaluate using DeepEval
    deepeval_results = evaluate(test_cases=[test_case], metrics=deepeval_metrics)

    # Prepare data for RAGAS evaluation
    ragas_data = {
        "question": [query],
        "answer": [generated_response],
        "contexts": [retrieved_contexts],
        "ground_truths": [ground_truth]
    }

    # Evaluate using RAGAS
    ragas_results = evaluate(ragas_data, metrics=[
        answer_relevancy,
        faithfulness,
        context_precision,
        context_recall
    ])

    # Combine results
    evaluation_results = {
        "deepeval": deepeval_results.to_dict(),
        "ragas": ragas_results.to_dict()
    }

    return evaluation_results


# Example End-to-End Pipeline
def main():
    # 1. Data Loading: Load PDF and Web documents
    directory_path = "path_to_your_pdf_directory"  # Replace with your directory file path
    pdf_text = load_pdf(directory_path)
    # Load web content from example URLs
    web_documents = load_web_content(["https://example.com/article1", "https://example.com/article2"])

    # 2. Text Preprocessing: Chunking text into manageable parts
    chunks = preprocess_text(pdf_text + "\n".join([doc["text"] for doc in web_documents]))

    # 3. Vector Store: Create a vector store from the chunks
    vector_store = create_vector_store(chunks)

    # 4. Retrieval Optimization: Perform retrieval and reranking
    query = "What is the impact of AI on the economy?"
    reranked_docs = rerank_documents(query, vector_store)

    # 5. Response Generation: Generate an answer using OpenAI GPT-4
    context = "\n".join([doc["text"] for doc in reranked_docs[:3]])  # Use top 3 reranked documents
    generated_response = generate_response(query, context)

    # 6. Evaluation: Evaluate the generated response
    ground_truth = "The impact of AI on the economy includes automation of jobs, increased productivity, and shifts in employment."
    evaluation_results = evaluate_response(query, generated_response, ground_truth, reranked_docs)

    # Print the results
    print("Generated Response:", generated_response)
    print("RAGAS Score:", evaluation_results['ragas'])
    print("DeepEval Score:", evaluation_results['deepeval'])

# Run the pipeline
if __name__ == "__main__":
    main()
