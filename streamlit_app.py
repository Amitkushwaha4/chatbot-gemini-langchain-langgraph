import streamlit as st
import uuid
from langchain.schema import HumanMessage
from langgraph_backend import chatbot  # backend graph

# ---------------------- Utility Functions ----------------------
def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    """Load conversation messages from the chatbot state (in-memory)"""
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    messages = state.values.get('messages', []) if state else []
    history = []
    for msg in messages:
        role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
        history.append({'role': role, 'content': msg.content})
    return history

# ---------------------- Session Setup ----------------------
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

add_thread(st.session_state['thread_id'])

st.set_page_config(page_title="LangGraph Chatbot", page_icon="💬")

# ---------------------- Sidebar UI ----------------------
st.sidebar.title('LangGraph Chatbot')
if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')
for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        st.session_state['message_history'] = load_conversation(thread_id)

# ---------------------- Main Chat UI ----------------------
st.title("Debora • Chat")

# Display conversation history
for msg in st.session_state['message_history']:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])

# User input
user_input = st.chat_input('Type here...')

if user_input:
    # Add user message to session + display it
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)

    # Prepare config for threading
    CONFIG = {
        "configurable": {"thread_id": st.session_state['thread_id']},
        "metadata": {"thread_id": st.session_state['thread_id']},
        "run_name": "chat_turn",
    }

    # Stream AI response in a single bubble
    with st.chat_message("assistant"):
        placeholder = st.empty()
        ai_text = ""
        for chunk, meta in chatbot.stream(
            {'messages': [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode='messages'
        ):
            ai_text += chunk.content
            placeholder.markdown(ai_text if ai_text.strip() else "…")

    # Save AI response in session history
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_text})
