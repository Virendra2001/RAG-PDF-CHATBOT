#================== - STEPS OF RAG SYSTEM PHASE:2 - ============================================================

# 1. user send the query to the llm 
# 2. convert the user query into the embeddings, means into the vector [vector like a number of list ]
# 3. then these query goes to the retriver 
# 4. then retriever goes to the vector db 
# 5. then retriver searches similar chunks base on the user query (EX= top-3 chunks, top-5 chunks....n)
# 6. after finding similar chunks , it return for query , we also call this relevant context 
#     means (jo mere pass saval aya tha usse hi relevent context maine nikala aur yaha pe maine similar chunks ko sava kr diya )

# 7. after saving these similar chunks, we add a user query,(which query-user query )
# 8. after that we will go toward prompt template(wy we use prompt template- because we deside the role and Ai behave properly , )
# 9. after that, that prompt we send to the LLM (now the brain of LLM, work on these PDF data and a similar data of the query and also reponse on question/ quesry )
# 10. and after that its generate a response 
#-----------------      ---------------------------       --------------------     ---------------      ----------------

#===================================================================
# CODE OF RETRIVERS [THIS IS A PHASE-2]
#===================================================================

#=========== import imp library =======================================================================
import os
from dotenv import load_dotenv                              # ---> to get the API_KEY from .env file 
from langchain_huggingface import HuggingFaceEmbeddings     # ---> it is used to generate the menbeddings 
from langchain_community.vectorstores import Chroma         # ---> to retrieve the chunks from chroma-db folder 
from langchain_groq import ChatGroq                         # ---> to load the LLM model / nased on llm it gives answer to the user 
from langchain_core.prompts import ChatPromptTemplate       # ---> to create a prompt template 
from langchain_core.output_parsers import StrOutputParser   # ---> to create a chain 

# =============== Load API key ===============================================================================
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# =============== load the embedding model ====================================================================
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# =============== create a vector store (to retrieve the datasets from chroma-db) =============================
vectorstore = Chroma(persist_directory = "Chroma-DB",
                      embedding_function = embedding_model)

# ============== create a retrieveal ===========================================================================
retriever = vectorstore.as_retriever(search_type = "mmr",     # we can us "similarity" search also it is // mmr finds relevant and diverse docu 
                                     search_kwargs = {"k":5,  # i want top 5 similar document so thats why = k:5  
                                     "fetch_k":10,              # means, it consider intially 10 docum.// i want 10 answer after we use mmr in that 10 ans and then i will get 5 ans 
                                     "lambda_mult":0.5})        # it balance between relevance and diversity 

# =============== Load LLM model ==========================================================================
llm_model = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=api_key,
    temperature=0.5
)

# ===== Create prompt template ============================================================================
prompt = ChatPromptTemplate.from_messages([                     # you can use from_template as well, bu using messaages is easy because we give role and co
    ("system", """you are a helpful AI assistant.
    use ONLY the provided context to answer the question.
    If the answer is not present in the context,
    say: 'I could not find the answer in the document.'"""),

    ("human", """Context: {context}
                 Question:{question}""")])


# ============== create output parser ==============================================================================
parser = StrOutputParser()

# =============== create RAG chain ===============================================================================
rag_chain = prompt | llm_model | parser 

# ================ chat loop for keep chating to the ai / when they enter 0 then loop is stop ========================
print("RAG system created")
print("press 0 to exit")  # to stop the chat 

while True:
    query = input("You: ") # it is a input statement
    if query == "0":
        break

    # Retrieve relevant documents
    docs = retriever.invoke(query)  # query goes to the retriever 

    # Convert documents into context 
    context = "\n\n".join([i.page_content for i in docs])
    
    # now send this(context) and (question) through RAG chain to the llm_model 
    response = rag_chain.invoke({"context":context,
                                 "question":query})

    # display final answer 
    print(f"\nAi :- {response}")  #.content



