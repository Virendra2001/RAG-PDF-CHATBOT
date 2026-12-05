#===================== NOTES OF Retrievers ================================================================
# - Types os retriever 
#     there are two types of retrievers
#     1. By data source (wikioidia, Arxiv, PubMed, etc)



#     2. By retrieval strategy (Similarity, MMP, MultiQuery, etc) ==> in the RAG we this Retriever [IMP]
#         - First go to vectore store code for an imp information 

#         - Now, you know that retrivers are not only used for basic similarity search strategies.
#         - They also provide some powerfull search stratrgies that makes them more powerfull and they are runnablle as well, 
#         - which makes them suitable for building chains.

#     SEARCHSTRATEGIES OF RETRIEVER 
#         - In most RAG systems, retrievers mainly use three core retrieval strategies.
#         - These are the ones you will see most often in real projects and tutorials 

# #          1. Similarity search 
#                 - The system compares the query vector with DOC vectors using similarity metrics like:- 
#                  - Cosine similarity 
#                  - Dot product 
#                  - Euclidenan distance 
#                 - The retriver finds the most similar vectors.
#                 - Top-K documents are retrieved 

# #          2. MMP (Max Marginal Relevance)
# #          3. MutiQuery Retriever

#=============================================================================================================================

# from langchain_core.documents import Document 
from langchain_community.vectorstores import Chroma 
from langchain_community.embeddings import HuggingFaceEmbeddings


# 2. Create documents
texts = [
    "Python is a programming language",
    "Python is used for machine learning",
    "RAG stands for Retrieval Augmented Generation",
    "Vector database stores embeddings",
    "LangChain is used to develop LLM applications"]

# 3. Create Embeddings models 
embedding_model = HuggingFaceEmbeddings()  # if you not give model, its okay it automativally capture the model 

# 4. Create a vector database 
vectorstore = Chroma.from_texts(texts,
                                embedding_model)

# 5. similarity serach 
similarity_retriever = vectorstore.as_retriever(search_type = "similarity",       # type of search  
                                                search_kwargs = {"k":3})          # top-3 similar search / top-3 answer it will gives 

print("\n================ Similarity Search Results ===================\n")

similarity_docs = similarity_retriever.invoke("what is gradient decent")

for i in similarity_docs:
    print(i.page_content)

mmr_retriever = vectorstore.as_retriever(search_type = "mmr",
                                         search_kwargs = {"k":3})

print("\n================ MMR Results ==================================\n")

mmr_docs = mmr_retriever.invoke("what is gradient decent")

for i in mmr_docs:
    print(i.page_content)



# sso we dont run this now because it consume my laptop ram to store the chunka 
