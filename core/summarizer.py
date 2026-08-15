from utils.llm_connection import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text_chunks(text: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    return splitter.split_text(text)

def summarize(text: str) -> str:

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ])

    map_chain = prompt_template | llm | StrOutputParser()
    chunks = split_text_chunks(text)
    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]
    
    summrise_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points.",
        ),
        ("human", "{text}"),
    ])

    text = "\n".join(chunk_summaries)

    combined_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | summrise_template | llm | StrOutputParser()
    )

    return combined_chain.invoke(chunk_summaries)

def generate_title(text: str) -> str:
    title_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the meeting transcript, generate a short professional meeting title "
            "(max 8 words). Only return the title, nothing else.",
        ),
        ("human", "{text}"),
    ])

    map_chain = title_template | llm | StrOutputParser()

    return map_chain.invoke({"text": text[:2000]})