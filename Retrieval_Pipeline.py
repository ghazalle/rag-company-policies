from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

persistent_directory="db/chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

#load embeddings and vectorstore
db=Chroma(
            embedding_function = embedding_model,
            persist_directory=persistent_directory,
            collection_metadata={"hnsw:space":"cosine"}
)

query = "What conditions must a full-time employee meet to request exceptional remote work, leave, or travel reimbursement, and when can it be rejected?"

retriever = db.as_retriever(search_kwargs={"k": 6})

retrieved_docs = retriever.invoke(query)

print(f"User Query: {query}")

for i, doc in enumerate(retrieved_docs, 1):
    print("__Context__")
    print(f"Document {i}: \n{doc.page_content}\n")
    