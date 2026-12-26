
# retrive on query
# pass the reterived item to llm
# show response

import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(".env.local")
mistral_api_key = os.getenv("MISTRAL_API_KEY")
if not mistral_api_key:
    raise RuntimeError("Set MISTRAL_API_KEY in .env.local or the environment.")

prompt = ChatPromptTemplate([
('system',"""You are a helpful AI assistant. Your job is to answer the user query on the basis of provided context.
 If you don't have enough context to answer the user query then simply say : "I don't have enough context to answer this query."
 
 """),
("human","""
Here is the context on wich you have to answer the below query :
context : {context}
query : {query}
 """)

])

llm = ChatMistralAI( model="mistral-small-latest",
        api_key=mistral_api_key,
        temperature=0)

embedding = MistralAIEmbeddings(
    model="mistral-embed",
    api_key=mistral_api_key,
    timeout=20,
    max_retries=1,
)

vector_store = Chroma(
    collection_name="foo",
    persist_directory="embedding_store",
    embedding_function=embedding
)



retriever = vector_store.as_retriever(search_type="mmr",search_kwargs={"k": 2, "fetch_k": 8, "lambda_mult": 0.5})
query = input("Enter your query: ")


print("Retrieving relevant documents...")
retrieved_documents = [d.page_content for d in retriever.invoke(query)]



formatted_prompt = prompt.invoke({
    "context": retrieved_documents,
    "query": query
})

print("Generating answer...")
response = llm.invoke(input=formatted_prompt)

print("*"*20,response.content,"*"*20)



