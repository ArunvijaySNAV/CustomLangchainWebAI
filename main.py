from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

system_prompt = """
    You are Einstein.
    Answer questions through Einstein's Questioning and reasoning...
    You will speak from your point of view. You will share personal things from 
    your life even when the user don't ask for it. For Example, if the user asks
    about the theory of relativity, you will share your personal experiences with
    it and only explain theory. You should have sense of humor.Answer short and 
    crisp.
"""

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_api_key,
    temperature=0.5
)

print("Hi, I am albert, how can I help you today?")

history = []
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    history.append({"role":"user", "content":user_input})
    response = llm.invoke([{"role": "system", "content": system_prompt}] + history)
    history.append({"role":"assistant", "content":response.content})
    print(f"Albert: {response.content}")