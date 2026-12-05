
import os
import tempfile
import shutil
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Chat With Your Book",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat With Your Book")
st.write("Upload your PDF book and ask questions using AI.")

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GROQ_API_KEY not found. Please check your .env file.")
    st.stop()


# ==========================================
# 2. LOAD MODELS
# ==========================================

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_llm():

    return ChatGroq(
        model="qwen/qwen3.8-27b",
        api_key=api_key,
        temperature=0.5
    )


embedding_model = load_embedding_model()
llm_model = load_llm()


# ==========================================
# 3. CREATE PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_messages([

    ("system", """
    You are a helpful AI assistant.

    Answer the user's question using ONLY the
    provided context from the uploaded PDF.

    If the answer is not available in the context,
    say:
    I could not find the answer in the document.
    """),

    ("human", """
    Context: {context}

    Question: {question}
    """)
])

parser = StrOutputParser()

rag_chain = prompt | llm_model | parser


# ==========================================
# 4. SESSION STATE
# ==========================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "book_name" not in st.session_state:
    st.session_state.book_name = None


# ==========================================
# 5. SIDEBAR - PDF UPLOAD
# ==========================================

with st.sidebar:

    st.header("📂 Upload Your Book")

    uploaded_file = st.file_uploader(
        "Choose your PDF book",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.info(f"Selected: {uploaded_file.name}")

        if st.button("🚀 Process PDF", use_container_width=True):

            temp_path = None

            try:

                with st.spinner("Processing your PDF..."):

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    # Load PDF
                    loader = PyPDFLoader(temp_path)
                    documents = loader.load()

                    # Split documents into chunks
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(documents)

                    if not chunks:
                        st.error("No readable text found in this PDF.")

                    else:

                        # Remove previous database
                        shutil.rmtree(
                            "Chroma-DB",
                            ignore_errors=True
                        )

                        # Create vector database
                        vector_store = Chroma.from_documents(
                            documents=chunks,
                            embedding=embedding_model,
                            persist_directory="Chroma-DB"
                        )

                        # Save in session state
                        st.session_state.vectorstore = vector_store
                        st.session_state.book_name = uploaded_file.name
                        st.session_state.chat_history = []

                        st.success("PDF processed successfully!")

                        st.write("Total Pages:", len(documents))
                        st.write("Total Chunks:", len(chunks))

            except Exception as e:

                st.error(f"Error: {str(e)}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()

    if st.session_state.book_name:

        st.success("📗 Book Ready")

        st.write(st.session_state.book_name)

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# ==========================================
# 6. MAIN CHAT INTERFACE
# ==========================================

if st.session_state.vectorstore is None:

    st.info("👈 First upload your PDF book from the sidebar.")

    st.markdown("""
    ### How to use this application?

    1. Upload your PDF book.
    2. Click on Process PDF.
    3. Wait until the database is created.
    4. Start asking questions.
    5. Get answers from your own book.
    """)

else:

    st.success(f"Currently reading: {st.session_state.book_name}")

    st.subheader("💬 Ask Questions About Your Book")

    # Display previous chat messages
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # User input
    user_query = st.chat_input(
        "Ask anything about your uploaded book..."
    )

    if user_query:

        # Display user question
        with st.chat_message("user"):

            st.markdown(user_query)

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })

        try:

            with st.chat_message("assistant"):

                with st.spinner("Searching your book..."):

                    # Create retriever
                    retriever = st.session_state.vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": 5,
                            "fetch_k": 10,
                            "lambda_mult": 0.5
                        }
                    )

                    # Retrieve relevant documents
                    docs = retriever.invoke(user_query)

                    # Convert documents into context
                    context = "\n\n".join(
                        [doc.page_content for doc in docs]
                    )

                    # Generate AI response
                    response = rag_chain.invoke({
                        "context": context,
                        "question": user_query
                    })

                    st.markdown(response)

                    # Save assistant response
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response
                    })

        except Exception as e:

            st.error(f"Something went wrong: {str(e)}")




# NOTE :- Command To Run the streamlit file :- 
# streamlit run streamlit_app.py