# Customer Support Triage App

This project contains a simple customer-support triage assistant built with Streamlit and OpenAI.

## Features

- Triage incoming customer complaints
- Search a local knowledge base
- Optionally use ChromaDB for better retrieval
- Escalate to a human when the answer is missing

## Setup

1. Create a virtual environment and activate it.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in your API keys.
4. Run the app:

   ```bash
   streamlit run app.py
   ```

## Notes

- The repository intentionally excludes `.env` and local database files.
- You will need a valid OpenAI API key to use the assistant.
