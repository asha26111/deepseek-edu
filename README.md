# DeepSeek EDU — AI-Powered Learning Platform
### Powered by Ollama (local LLM) • RAG • Mixture of Experts

No API key needed. Everything runs locally.

---

## 🏗️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | React 18, Vite, TailwindCSS, Zustand |
| **Backend** | FastAPI, Python 3.11+ |
| **LLM** | Ollama (local) — DeepSeek-R1, Llama3, Mistral, etc. |
| **Embeddings** | SentenceTransformers (all-MiniLM-L6-v2) |
| **Vector DB** | ChromaDB (persistent) |
| **SQL DB** | SQLite (default) or PostgreSQL |

---

## 🚀 Setup (3 steps)

### Step 1 — Install Ollama
Download from **https://ollama.com** and install.

Then pull a model (DeepSeek-R1 is recommended):
```bash
ollama serve                     # start Ollama
ollama pull deepseek-r1:1.5b    # ~1GB, fast
# or larger models:
# ollama pull deepseek-r1:7b
# ollama pull llama3
# ollama pull mistral
```

### Step 2 — Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python run.py                   # → http://localhost:8000
```

### Step 3 — Frontend
```bash
cd frontend
npm install
npm run dev                     # → http://localhost:5173
```

---

## ⚙️ Configuration (`backend/.env`)

```env
# Database — SQLite by default, zero setup
DATABASE_URL=sqlite:///./data/deepseek_edu.db

# Ollama — change model to any you've pulled
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=deepseek-r1:1.5b

# JWT
SECRET_KEY=change-this-in-production
```

To use a different model:
```bash
ollama pull llama3
# then in .env:
OLLAMA_MODEL=llama3
```

---

## 🧠 Architecture

### RAG Pipeline
1. Query → SentenceTransformers embeds it
2. ChromaDB finds top-K relevant knowledge chunks
3. Retrieved context injected into Ollama prompt

### Mixture of Experts (13 domains)
| Expert | Domain |
|--------|--------|
| 📐 Math Expert | Algebra, Calculus, Statistics |
| ⚛️ Physics Expert | Mechanics, Quantum, EM |
| 💻 CS Expert | Algorithms, ML, All languages |
| 🧪 Chemistry Expert | Organic, Inorganic, Physical |
| 🧬 Biology Expert | Genetics, Cell biology, Anatomy |
| 📜 History Expert | World history, Civilizations |
| 🌍 Geography Expert | Physical + Human geography |
| 📊 Economics Expert | Micro, Macro, Finance |
| 📚 Literature Expert | Analysis, Grammar, Writing |
| 🧠 Psychology Expert | Cognitive, Social, Clinical |
| 🤔 Philosophy Expert | Ethics, Logic, Epistemology |
| ∑ Advanced Math | Analysis, Algebra, Topology |
| 🎓 General Expert | Everything else |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/register` | Create account |
| POST | `/api/auth/login` | Login |
| GET | `/api/auth/me` | Current user |
| GET | `/api/chats` | List chats |
| POST | `/api/chats` | New chat |
| POST | `/api/chats/{id}/messages` | Send message → RAG+MoE+Ollama |
| GET | `/api/subjects` | List all subjects |
