import streamlit as st
from inference import chat

st.set_page_config(page_title="Domain Chatbot", page_icon="🤖")

st.title("🤖 Domain-Specific Chatbot")
st.write("Fine-tuned LLM using LoRA (CPU-friendly)")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Ask your question:")

if st.button("Send") and user_input:
    answer = chat(user_input)
    st.session_state.chat_history.append((user_input, answer))

for user, bot in st.session_state.chat_history:
    st.markdown(f"**You:** {user}")
    st.markdown(f"**Bot:** {bot}")
