import streamlit as st
from rag_chain import create_rag_chain

st.set_page_config(page_title="Google Doc RAG Chatbot")
st.title("📘 Google Doc RAG Chatbot")

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------- Load Document --------
if st.session_state.rag_chain is None:
    gdoc_url = st.text_input(
        "Paste a PUBLIC Google Doc URL",
        placeholder="https://docs.google.com/document/d/..."
    )

    if st.button("Load Document"):
        with st.spinner("Indexing document..."):
            st.session_state.rag_chain = create_rag_chain(gdoc_url)
            st.session_state.chat_history = []
        st.success("Document loaded. Start chatting!")
        st.rerun()

# -------- Chat UI --------
else:
    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(msg)

    user_query = st.chat_input("Ask a question")

    if user_query:
        st.session_state.chat_history.append(("user", user_query))
        with st.chat_message("user"):
            st.write(user_query)

        response = st.session_state.rag_chain(
            {
        "question": user_query,
        "chat_history": st.session_state.chat_history
            }
        )


        answer = response["answer"]
        confidence = response["confidence"]

        st.session_state.chat_history.append(("assistant", answer))
        with st.chat_message("assistant"):
            st.write(answer)
            st.caption(f"Confidence: {confidence}%")

    if st.button("🔄 Load another document"):
        st.session_state.rag_chain = None
        st.session_state.chat_history = []
        st.rerun()
