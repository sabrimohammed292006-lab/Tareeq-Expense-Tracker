# Tareeq Expense Tracker — Existing Ollama Model

This Streamlit app uses the already-installed `qwen38-local:latest` Ollama model by default. It does not require a Gemini API key or a new model download.

## Features

- Chat interface for expense messages.
- Optional receipt image upload (image processing depends on whether the selected Ollama model supports vision).
- Structured extraction validated with Pydantic.
- Multiple expenses per message.
- Unclear amounts are not saved; the app asks for clarification.
- Up to three attempts for failed model requests.
- SQLite storage and JSON export.

## Run on Windows

Open PowerShell in this project folder:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Make sure Ollama is running. Check installed models with:

```powershell
ollama list
```

The default model is `qwen38-local:latest`. Start the app:

```powershell
streamlit run app.py
```

Then open `http://localhost:8501`.

## Configuration

Copy `.env.example` to `.env` if you want to change the settings:

```env
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen38-local:latest
```

## Receipt image support

The app sends an uploaded image to Ollama. However, text-only models cannot understand images. If `qwen38-local:latest` is not a vision model, text expense extraction will work but receipt image extraction will return a clear error. Do not assume image support until it has been tested.

## Data safety

An expense is saved only when its amount is present and the model marks it as not needing clarification. The app never intentionally fills in a missing amount.
