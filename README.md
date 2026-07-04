# 💡 Insight Bot

An intelligent FAQ chatbot that instantly answers common questions about a tech product — built with Python, Streamlit, and scikit-learn.

## Features
- Understands questions even when worded differently from the exact FAQ (thanks to TF-IDF + Cosine Similarity matching)
- Clean, animated chat interface with typing indicator
- Gradient background and smooth fade-in animations for a polished feel
- Covers common topics: account management, subscriptions, notifications, security, and support

## Tech Stack
- Python
- Streamlit — web interface and chat UI
- scikit-learn — TF-IDF vectorization and cosine similarity for matching questions

## How It Works
1. Every FAQ question is converted into a numerical vector using TF-IDF, which captures which words matter most in each question.
2. When a user asks something, their question is converted into a vector the same way.
3. Cosine similarity compares the user's question against all FAQ questions to find the closest match.
4. If the similarity score is high enough, the matching answer is returned. Otherwise, the bot politely says it doesn't know.

## How to Run Locally
1. Clone this repository
2. Install dependencies: pip install -r requirements.txt
3. Run the app: streamlit run app.py
4. Open the local URL shown in your terminal

## Future Improvements
- Allow admins to add/edit FAQs through the UI
- Support multiple products/topics with a dropdown selector
- Add voice input support

---
Built as part of the CodeAlpha Artificial Intelligence Internship.