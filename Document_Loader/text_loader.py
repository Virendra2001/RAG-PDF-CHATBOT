# from langchain_community.document_loaders import TextLoader 
# from langchain_text_splitters import CharacterTextSplitter



# data = TextLoader("RAG_INT.txt",encoding = "utf-8")  # we are already in the Documents loader folder so that we need give path only file 
#                                                      # NOTE :- encoding = "utf-8" :- iska kam text file ke andar likhe charcter ko 
#                                                      # computer ke samjhne layak format me read karna hai 
# doc = data.load()

# print(len(doc))

#======================================= 2nd =============================================================================================

from langchain_community.document_loaders import TextLoader 
from langchain_text_splitters import CharacterTextSplitter 

loader = TextLoader("notes.txt")
docs = loader.load()    

splitter = CharacterTextSplitter(separator = "",
                                 chunk_size = 10,   # means - 10 charecter ka 1 chunks 
                                 chunk_overlap = 1) # har ek chunk me pahile wale ka 1 charecter ayega 
chunks = splitter.split_documents(docs,)

# print(len(chunks))
for i in chunks:
    print(i.page_content)  # i.page_content :-  to see the only  page_content 
    print()