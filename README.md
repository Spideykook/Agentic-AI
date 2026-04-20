# 🤖 Agentic AI Course Assistant

This project is an AI assistant I built for our Agentic AI course to help students understand concepts, revise topics, and even handle small calculations during study sessions.

It uses a mix of **RAG (Retrieval-Augmented Generation)**, a **tool-based workflow**, and a **self-check mechanism** to make sure answers stay accurate and grounded in course material.

---

## 🚀 What this project does

* Answers questions using actual course notes (not guessing)
* Handles math queries like percentages using a safe calculator
* Remembers conversation context
* Evaluates its own answers and retries if needed

---

## 🧠 How it works (in simple terms)

The whole system is built as a **graph of steps (LangGraph)**:

* First, it stores your question in memory
* Then it decides what to do:

  * retrieve info (course concept)
  * use tool (math)
  * or just respond (small talk)
* If needed, it pulls relevant notes from the knowledge base
* It generates an answer
* Then it *checks itself* — if the answer isn’t good enough, it retries

---

## 📚 Knowledge Base

* Built using **ChromaDB**
* Uses **Sentence Transformers (all-MiniLM-L6-v2)** for embeddings
* Contains **10 structured course documents**
* Retrieves top 3 relevant chunks for each query

---

## 🧮 Calculator Tool

Instead of using `eval()` (unsafe), I implemented a **safe calculator using AST parsing**.

It supports:

* basic arithmetic
* percentage queries like `15% of 4000`

---

## 📊 Evaluation

I tested the system across different scenarios including:

* factual questions
* multi-turn conversations
* edge cases / out-of-scope prompts

**Results:**

* Faithfulness: 0.92
* Answer Relevancy: 0.895
* Context Precision: 1.0

It also correctly refuses to answer things outside the course (like random unrelated questions).

---

## 🌐 Streamlit UI

The project is deployed using Streamlit and includes:

* chat interface
* conversation memory
* reset button
* debug view (route, score, tool output)

---

## ▶️ How to run

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

pip install -r requirements.txt
streamlit run capstone_streamlit.py
```

---

## 🔐 Environment setup

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

---

## 🛠️ Tech stack

* LangGraph
* LangChain
* Groq (LLaMA 3)
* ChromaDB
* Sentence Transformers
* Streamlit

---

## 💭 What I learned

This project really helped me understand:

* how agent-based systems actually work
* how to control hallucinations using evaluation loops
* how to structure multi-step AI workflows
* and how much difference good retrieval makes

---

## 🔮 Future improvements

* hybrid search (vector + keyword)
* better prompt tuning
* deploying it publicly

---

## 👩‍💻 About me

Bedaanntica Paul
B.Tech CSE, KIIT University

---

If you found this interesting, feel free to ⭐ the repo!
