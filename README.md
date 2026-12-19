# RAG AI Teaching Assistant

An AI assistant that answers questions about a video course and tells you **which video and which timestamp** to open. It runs fully on your own machine: speech-to-text with Whisper, embeddings and answers from local Ollama models, and a dark-themed web interface built with FastAPI.

Example question: *"Where is the CSS box model explained?"*
Example answer: a short explanation, plus the matching videos with start and end times.

## How it works

```
Videos (.mp4)
   |  ffmpeg
   v
Audio (.mp3)
   |  Whisper large-v2 (Hindi speech translated to English text, with timestamps)
   v
JSON transcript chunks
   |  bge-m3 embeddings (Ollama)
   v
embeddings.joblib  (pandas DataFrame: chunk text, video, time range, embedding)

Question -> bge-m3 embedding -> cosine similarity -> top matching chunks
         -> prompt -> llama3.2 (Ollama) -> answer with video number and timestamps
```

## Features

- Converts a whole folder of course videos into searchable transcript chunks
- Semantic search over the transcripts with `bge-m3` embeddings
- Answers generated locally with `llama3.2`, so no API keys and no cloud costs
- Shows the matching video moments with start and end time and a match score
- Web interface in a dark theme, with a system status panel and an adjustable search depth
- Terminal version available through `process_incoming.py`

## Tech stack

Python, Whisper, FFmpeg, Ollama (`bge-m3`, `llama3.2`), Pandas, NumPy, scikit-learn, joblib, FastAPI, Uvicorn, HTML, CSS, JavaScript

## Project structure

```
RAG-based-AI/
├── video_to_mp3.py        Step 2: videos -> mp3
├── mp3_to_json.py         Step 3: mp3 -> transcript JSON (Whisper)
├── preprocess_json.py     Step 4: JSON -> embeddings.joblib
├── process_incoming.py    Step 5: ask questions in the terminal
├── embeddings.joblib      Generated vector data (see note on file size)
├── json/                  Generated transcripts
├── Web Interface/
│   ├── app.py             FastAPI backend
│   ├── requirements.txt
│   ├── README_WEB.md
│   └── static/
│       ├── index.html
│       ├── style.css
│       └── script.js
├── videos/                Your source videos (not in the repo)
└── audios/                Generated mp3 files (not in the repo)
```

## Requirements

- Python 3.10 or newer
- [FFmpeg](https://ffmpeg.org/download.html) available on your PATH
- [Ollama](https://ollama.com) installed and running
- Python packages:

```bash
pip install openai-whisper pandas numpy scikit-learn joblib requests
pip install -r "Web Interface/requirements.txt"
```

Pull the two Ollama models once:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

## Use it with your own videos

### 1. Add your videos
Create a `videos` folder and put your `.mp4` files in it. Create empty `audios` and `json` folders too.

The scripts read the video number and title from the file name, so name each file like this:

```
Title of the lesson ｜ extra text #12.mp4
```

The title is the text before ` ｜ ` (a full-width bar character), and the number comes after ` #`. Keep underscores out of titles, because `mp3_to_json.py` uses `_` to split number and title.

### 2. Convert videos to mp3
```bash
python video_to_mp3.py
```

### 3. Transcribe the audio
```bash
python mp3_to_json.py
```
This uses Whisper `large-v2` with `language='hi'` and `task='translate'`, so Hindi speech becomes English text. For another language, change those two values in the script. A GPU makes this step much faster.

### 4. Build the embeddings
```bash
python preprocess_json.py
```
Ollama must be running. This creates `embeddings.joblib`.

### 5. Ask questions

**In the web interface (recommended):**

```bash
cd "Web Interface"
pip install -r requirements.txt
python app.py
```

Your browser opens at http://127.0.0.1:8000.

`app.py` looks for `embeddings.joblib` in its own folder or in the folder you run it from. If your file is one level up, copy it into `Web Interface/` or point to it:

```bash
# Windows (cmd)
set EMBEDDINGS_FILE=..\embeddings.joblib
# Linux / macOS
export EMBEDDINGS_FILE=../embeddings.joblib
```

**In the terminal:**

```bash
python process_incoming.py
```
This writes the prompt to `prompt.txt` and the answer to `responce.txt`.

## Web interface settings

All settings are optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama is running |
| `EMBED_MODEL` | `bge-m3` | Embedding model (must match the one used in step 4) |
| `LLM_MODEL` | `llama3.2` | Model that writes the answer |
| `EMBEDDINGS_FILE` | `embeddings.joblib` | Path to the embeddings file |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server address |

API endpoints: `GET /api/status`, `POST /api/ask` (`{"question": "...", "top_k": 5}`), `POST /api/reload`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot reach Ollama" | Start Ollama (`ollama serve` or open the app) and use "Check again" in the sidebar |
| "Course data missing" | Put `embeddings.joblib` next to `app.py`, or set `EMBEDDINGS_FILE` |
| Model missing in the status panel | Run `ollama pull bge-m3` or `ollama pull llama3.2` |
| `ffmpeg` not found | Install FFmpeg and add it to your PATH |
| First answer is slow | llama3.2 has to load into memory; later answers are faster |
| Answers mention the wrong video | Increase "Video moments to use" in the sidebar |

## Notes

- `videos/` and `audios/` are excluded from Git because of their size. GitHub rejects files over 100 MB, so check the size of `embeddings.joblib` before pushing it.
- Answers come from a small local model and can be wrong. Open the suggested video to confirm.
- Embeddings must be created and queried with the same model (`bge-m3`), otherwise results will be meaningless.

## Author

**Jeeblal Mahto**, BCA student at Sai Nath University, Ranchi.
GitHub: [@Jeeblal](https://github.com/Jeeblal)
