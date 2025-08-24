from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------------- Graph and State ----------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def _build_prompt(messages: list[BaseMessage]) -> str:
    recent = messages[-6:]
    system = (
        "You are Debora, a friendly, helpful, and curious AI assistant.\n"
        "- Be natural and concise.\n"
        "- Avoid repeating the user's words verbatim.\n"
        "- Ask relevant follow-up questions.\n"
        "- If the user gives very short/negative replies, gently change the topic.\n"
    )
    convo = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Debora"
        content = " ".join(str(msg.content).split())
        convo.append(f"{role}: {content}")
    convo.append("Debora:")
    return system + "\n".join(convo)

def _clean_model_output(raw: str, prompt: str) -> str:
    out = raw.replace(prompt, "").strip()
    if "User:" in out:
        out = out.split("User:")[0].strip()
    if "Debora:" in out:
        parts = [p.strip() for p in out.split("Debora:") if p.strip()]
        if parts:
            out = parts[0]
    if not out:
        out = "Got it! Tell me a bit more so I can help better."
    return out

# ---------------- Gemini Model ----------------
gemini_model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    api_key=GEMINI_API_KEY
)

# ---------------- Chat Node ----------------
def chat_node(state: ChatState):
    prompt = _build_prompt(state["messages"])
    try:
        response = gemini_model([HumanMessage(content=prompt)])
        cleaned = _clean_model_output(response.content, prompt)
    except Exception as e:
        print(f"Warning: Gemini API failed: {e}")
        cleaned = "Hello! I'm Debora. I’m here to chat with you. (Fallback response)"
    return {"messages": [AIMessage(content=cleaned)]}

# ---------------- Checkpointer ----------------
checkpointer = InMemorySaver()

# ---------------- State Graph ----------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# Compile chatbot
chatbot = graph.compile(checkpointer=checkpointer)
