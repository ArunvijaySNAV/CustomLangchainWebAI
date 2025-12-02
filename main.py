from dotenv import load_dotenv
import os
import gradio as gr

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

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

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user", "{input}")
])

chain = prompt | llm | StrOutputParser()

print("Hi, I am albert, how can I help you today?")

history = []

def chat(user_input, history):

    Langchain_history = []
    for item in history:
        if item['role'] == "user":
            Langchain_history.append(HumanMessage(content=item['content']))
        elif item['role'] == "assistant":
            Langchain_history.append(AIMessage(content=item['content']))

    response = chain.invoke({"input": user_input, "history": history})

    return "", history + [{"role": "user", "content": user_input},
                {"role": "assistant", "content": response}]

def clear_chat():
    return "", []

# frontend for AI chatbot.

page = gr.Blocks(
    title="EinsteinX"
)

with page:
    gr.Markdown(
        """
        <H2>Chat with Einstein</H2>
        Welcome to your personal conversation with albert.
        """
    )

    chatbot = gr.Chatbot(avatar_images=[None, "einstein.png"],
                         show_label=False)

    msg = gr.Textbox(show_label=False, placeholder="Ask Einstein anything...")

    msg.submit(chat, [msg, chatbot], [msg, chatbot])

    clear = gr.Button("Clear chat", variant="Secondary")
    clear.click(clear_chat, outputs=[msg, chatbot])

page.launch(share=True)