# this file is used to store the data 


# 1] load the pdf
# 2] split into chunks 
# 3] create the embeddings 
# 4] store into chroma db 



from langchain_community.document_loaders import PyPDFLoader          # it is used to load the pdf 
from langchain_text_splitters import RecursiveCharacterTextSplitter   # it is used to chunks the data 
from langchain_huggingface import HuggingFaceEmbeddings               # it is used to generate the menbeddings 
from langchain_community.vectorstores import Chroma                  # it is used to store the embeddings 
from dotenv import load_dotenv  # it is used to load the API_KEY from the .env file 

load_dotenv()

# ===== Load documents ===============================================================================================================================================
data = PyPDFLoader("Document_Loader/PYTHON PROGRAMMING NOTES.pdf")  # uf you want to upload the new pdf then / you need to remove the Chroma-DB persist directory 
doc = data.load()

#===============split the data means convert into chunks======================
splitter = RecursiveCharacterTextSplitter(chunk_size = 1000,
                                          chunk_overlap = 200)
chunks = splitter.split_documents(doc)

#================= create embedding ======================================
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

# =================embedding store into the vectors store ===========================================
vector_store = Chroma.from_documents(documents = chunks,
                                     embedding = embedding_model,
                                     persist_directory = "Chroma-DB")  # this create a new folder call Chroma_DB




# STEPS OF DATA LOADING AND CHUNKING IN THE RAG :- [IT IS A PHASE ONE 1]

# 1. We have a PDF 
# 2. Load the PDF (using a documents loader) 
# 3. Split the Text (using text splitter):-  
#                     EX= based on the text splitting we create a chunks :- chunk-1, chunk-2, chunk-3, chunk-4, chunk-5........n
#                     WHY WE SPLIT THE DATA:- because we cannto send the large data at one to the model so that why we need to devide data into a small packates 

# 4. after documents splitting, we use embedding model (ex= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))
#         after using this embedding model, we create a embeddings of all this chunks 

# 5. After creating embedding of these chunks, we store into the vector database 