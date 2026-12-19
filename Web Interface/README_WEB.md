# Web interface for the RAG AI Teaching Assistant

## Folder layout (put everything in your project folder)
```
your-project/
  embeddings.joblib      <- created by preprocess_json.py
  app.py                 <- new (FastAPI backend)
  requirements.txt       <- new
  static/
    index.html           <- new
    style.css            <- new
    script.js            <- new
  (your existing scripts stay untouched)
```

## Run
1. Make sure Ollama is running and the models are pulled:
   `ollama pull bge-m3` and `ollama pull llama3.2`
2. Install packages: `pip install -r requirements.txt`
3. Start the app: `python app.py`
4. Your browser opens http://127.0.0.1:8000 automatically.

Optional settings (environment variables): OLLAMA_URL, EMBED_MODEL, LLM_MODEL, EMBEDDINGS_FILE, HOST, PORT.
