import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

#load .txt files from the docs directory 
def load_documents(docs_path="docs"):
    """load all .txt files from the docs directory"""
    print(f"load all .txt documents from {docs_path} file")
    
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} is not exist, please create it and add your company files")
    
    loader = DirectoryLoader(
        path=docs_path ,
        glob="*.txt" ,
        loader_cls=TextLoader
    )

    documents = loader.load()

    if len(documents)==0:
        raise FileNotFoundError(f"There is no .txt file in {docs_path}. please add your company documents")
    
    #preview the first two documents
    ''' for i , doc in enumerate(documents[:2]):
        print(f"\nDocument {1+i}: ")
        print(f" Source: {doc.metadata['source']}")
        print(f" Content Length: {len(doc.page_content)} characters ")
        print(f" Content preview: {doc.page_content[:100]} ")
        print(f" metadata: {doc.metadata}") ''' 
    
    return documents  
#Split the documents into smaller chunks

def split_documents(documents, chunk_size = 800, chunk_overlap = 100):
    """Split documents into smaller chunks with overlap 100"""
    print("Split documents into chunks")
    
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    chunks = text_splitter.split_documents(documents)
    
#preview the first 5 chunks
    ''' if chunks:
        
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n----chunk {1+i}----")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} Characters")
            print(f"Content:")
            print(f"{chunk.page_content}")
            print("*" * 50)
            
        if len(chunks) > 5:
            print(f"....and  {len(chunks) - 5} more") '''
            
    return chunks
            
    
#Embedding & creating ChromaDB vector store
def create_vector_store(chunks,persist_directory="db/chroma_db" ):
    """Create and persist ChromaDB vectore store"""
    print("Creating embeddings and storing it in ChromaDB")
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    #create ChromaDB vectore store
    
    print(f"....Creating vectore store....")
    vectorstore = Chroma.from_documents(
        embedding = embedding_model,
        documents=chunks,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space":"cosine"}
        )
    print("Finished creating vectore store")
    print(f"vector store created and saved to {persist_directory}")
    
    return vectorstore
    

    
def main():
    print("Main function")
    documents = load_documents(docs_path="docs")
    chunks=split_documents(documents)
    vectorstore = create_vector_store(chunks)    

if __name__=="__main__":
    main()
        

