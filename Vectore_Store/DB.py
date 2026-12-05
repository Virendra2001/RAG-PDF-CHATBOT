from langchain_community.vectorstores import Chroma 
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from langchain_core.documents import Document  # this library is used to create our own documents / it same like a pdf loader 

# create documents 
docs = [Document(page_content = "python is a easy language , it is widwly used in Artificial Intelligence.",metadata = {"source":"AI_book"}),
        Document(page_content = "panda is used for data analysis in python.",metadat = {"source":"DataScienceBook"}),
        Document(page_content = "Neural network are used in deep learning.",metadata = {"source":"DL_book"})]


# enbedding 
model = "sentence-transformers/all-MiniLM-L6-v2"
embedding_model = HuggingFaceEmbeddings(model_name= model)

# vectore store 
vectorstore = Chroma.from_documents(documents = docs,
                                    embedding = embedding_model,
                                    persist_directory = "chroma-db")




