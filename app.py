# app.py
# Insight Bot - an FAQ Chatbot with a polished, animated UI.
# Core logic (TF-IDF + Cosine Similarity) is the same as before.
# What's new: custom CSS for gradients, fade-in animations, a typing
# indicator effect, and nicer chat bubbles.

import time
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE CONFIG (must be first Streamlit command)
# -----------------------------
st.set_page_config(page_title="Insight Bot", page_icon="💡", layout="centered")

# -----------------------------
# CUSTOM CSS: gradients, animations, chat bubble styling
# -----------------------------
st.markdown("""
<style>
/* Overall app background - subtle animated gradient */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    background-size: 400% 400%;
    animation: gradientShift 15s ease infinite;
}
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Header container */
.header-box {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
    animation: fadeInDown 0.8s ease;
}
.header-box h1 {
    font-size: 2.4rem;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-size: 200% auto;
    animation: shine 4s linear infinite;
    font-weight: 800;
    margin-bottom: 0;
}
.header-box p {
    color: #cbd5e1;
    font-size: 1rem;
    margin-top: 0.3rem;
}
@keyframes shine {
    to { background-position: 200% center; }
}
@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-15px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Chat message bubbles fade/slide in */
[data-testid="stChatMessage"] {
    animation: fadeInUp 0.4s ease;
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Example question chips */
.chip {
    display: inline-block;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 20px;
    padding: 6px 14px;
    margin: 4px;
    font-size: 0.85rem;
    color: #e2e8f0;
    transition: all 0.25s ease;
}
.chip:hover {
    background: rgba(167,139,250,0.25);
    border-color: #a78bfa;
    transform: translateY(-2px);
}

/* Footer */
.footer-note {
    text-align: center;
    color: #94a3b8;
    font-size: 0.8rem;
    margin-top: 2rem;
    animation: fadeInUp 1s ease;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# STEP 1: Our FAQ knowledge base
# -----------------------------
faq_data = [
    {"question": "How do I reset my password?",
     "answer": "Go to Settings > Account > Reset Password, and follow the instructions sent to your email."},
    {"question": "How do I create a new account?",
     "answer": "Tap 'Sign Up' on the login screen, enter your email and password, then verify your email."},
    {"question": "Why am I not receiving notifications?",
     "answer": "Check that notifications are enabled in your phone's Settings > Apps > [App Name] > Notifications."},
    {"question": "How do I cancel my subscription?",
     "answer": "Go to Settings > Subscription > Manage Plan, then tap 'Cancel Subscription'."},
    {"question": "How do I update the app?",
     "answer": "Visit the App Store or Google Play Store, search for the app, and tap 'Update' if available."},
    {"question": "How do I delete my account?",
     "answer": "Go to Settings > Account > Delete Account. Note this action is permanent and cannot be undone."},
    {"question": "How do I change my email address?",
     "answer": "Go to Settings > Account > Edit Profile, update your email, and verify the new address."},
    {"question": "Is my data secure?",
     "answer": "Yes, all data is encrypted both in transit and at rest, following industry-standard security practices."},
    {"question": "How do I contact customer support?",
     "answer": "Go to Settings > Help & Support, or email us directly at support@example.com."},
    {"question": "What payment methods are accepted?",
     "answer": "We accept credit/debit cards, PayPal, and major digital wallets like Google Pay and Apple Pay."},
]

# -----------------------------
# STEP 2: Prepare the questions for comparison
# -----------------------------
questions = [item["question"] for item in faq_data]
vectorizer = TfidfVectorizer(stop_words="english")
question_vectors = vectorizer.fit_transform(questions)

# -----------------------------
# STEP 3: Function to find the best matching answer
# -----------------------------
def get_best_answer(user_question, threshold=0.45):
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, question_vectors)[0]
    best_match_index = similarities.argmax()
    best_score = similarities[best_match_index]

    if best_score < threshold:
        return "I'm sorry, I don't have an answer for that. Try asking something else, or contact support@example.com."

    return faq_data[best_match_index]["answer"]

# -----------------------------
# STEP 4: Header
# -----------------------------
st.markdown("""
<div class="header-box">
    <h1>💡 Insight Bot</h1>
    <p>Ask me anything about the app — account, subscriptions, notifications, and more!</p>
</div>
""", unsafe_allow_html=True)

# Example question chips
chip_html = "".join([f'<span class="chip">{q}</span>' for q in questions[:5]])
st.markdown(f'<div style="text-align:center; margin-bottom: 1rem;">{chip_html}</div>', unsafe_allow_html=True)

# -----------------------------
# STEP 5: Chat logic with typing animation
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        ("bot", "Hi there! 👋 I'm Insight Bot. Ask me a question about the app and I'll do my best to help.")
    ]

# Display existing chat history
for sender, message in st.session_state.chat_history:
    avatar = "🧑" if sender == "user" else "💡"
    st.chat_message(sender, avatar=avatar).write(message)

# Input box
user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.chat_history.append(("user", user_input))
    st.chat_message("user", avatar="🧑").write(user_input)

    with st.chat_message("bot", avatar="💡"):
        placeholder = st.empty()
        placeholder.markdown("_Insight Bot is typing..._ ⏳")
        time.sleep(0.9)
        answer = get_best_answer(user_input)
        placeholder.markdown(answer)

    st.session_state.chat_history.append(("bot", answer))

# -----------------------------
# Footer
# -----------------------------
st.markdown('<div class="footer-note">Built with Python, Streamlit & scikit-learn ✨</div>', unsafe_allow_html=True)