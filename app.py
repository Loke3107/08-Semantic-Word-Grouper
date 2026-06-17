from openai import OpenAI
from dotenv import load_dotenv
import streamlit as st
import os
import numpy as np
from sklearn.cluster import AgglomerativeClustering

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)

    return np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

st.title("🧠 Semantic Word Grouper \n Enter a word in each box below:")

word1 = st.text_input("Enter first word:")
word2 = st.text_input("Enter second word:")
word3 = st.text_input("Enter third word:")
word4 = st.text_input("Enter fourth word:")
word5 = st.text_input("Enter fifth word:")


if st.button("Group Words"):
    st.write("Grouping Started...")

    words =[word1, word2, word3, word4, word5]

    words = [w.strip() for w in words if w.strip()]

    if len(words) < 2:
        st.warning("Enter at least 2 words.")
        st.stop()

    st.write("Words Entered...")

    st.write(words)

    embeddings=[]

    for word in words:
        emb = get_embedding(word)
        embeddings.append(emb)
    st.success("Embeddings Generated...")

    # Perform clustering

    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=0.8)

    # st.write(type(embeddings))
    # st.write(len(embeddings))
    # st.write(type(embeddings[0]))
    labels = clustering.fit_predict(embeddings)

    groups ={}

    for word, label in zip(words, labels):
        if label not in groups:
            groups[label] = []
        groups[label].append(word)

    st.write("Clustering Completed...")
    st.subheader("Word Groups:")

    for label, group_words in groups.items():
        st.write(f"### Group {label}")
        for word in group_words:
            st.write(f"- {word}")