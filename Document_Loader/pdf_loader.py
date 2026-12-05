
# ====================================================
# 2. THIS IS A TOEKN TEXT SPLITTER 
#===================================================

# import IMP library 
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import TokenTextSplitter 
# # pip install tiktoken  ------> this is not install in my laptop so thats why it gives an error

# # Load the data  
# data = PyPDFLoader("PYTHON PROGRAMMING NOTES.pdf")
# docs = data.load()

# # Split the data means convert into token / it is like a chunks   (THIS IS 2ND SPLITTING TECHNIQUES) --[NOTE:- TO UNDERSTAND HOW CHUNKS WORK GO TO THE THIS WEBSITE:= ChunkViz]
# splitter = TokenTextSplitter(chunk_size = 200,    #-----> we create a object
#                              chunk_overlap = 20)
# chunks = splitter.split_documents(docs)

# print(len(chunks))


# for i in chunks:
#     print(i.page_content)

#======================================================
# 3. RECURSIVE CHARACTER TEXT SPLITTER [ THIS I V.IMP ]
#======================================================

# import IMP library 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 

# Load the data  
data = PyPDFLoader("PYTHON PROGRAMMING NOTES.pdf")
docs = data.load()

#split the data into chunks =  [NOTE:- TO UNDERSTAND HOW CHUNKS WORK GO TO THE THIS WEBSITE:= ChunkViz]
splitter = RecursiveCharacterTextSplitter(chunk_size = 200,    #-----> we create a object
                             chunk_overlap = 20)
chunks = splitter.split_documents(docs)

for i in chunks:
    print(i.page_content)
    print()
    