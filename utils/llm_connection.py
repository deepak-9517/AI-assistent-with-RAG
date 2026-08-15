from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI

llm = ChatMistralAI(model="mistral-small-latest", temperature=0.3)