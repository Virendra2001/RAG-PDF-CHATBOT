from langchain_community.document_loaders import WebBaseLoader
# pip install beautifulsoup4 requests

# to load the web base first we need a url of website 

url = "https://www.apple.com/in/mac/"

data = WebBaseLoader(url)
docs = data.load()

print(docs[0].page_content)


# NOTE :- this code is working but we dont have a required packages so thats why this code give a error 
# pip install beautifulsoup4 requests