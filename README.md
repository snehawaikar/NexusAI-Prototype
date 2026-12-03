# NexusAI — Intelligent IT Support & Issue Resolution Platform

A small, runnable academic prototype built with Streamlit, Python, scikit-learn and SQLite.

## Features
- Employee ticket submission
- Suggested ticket category (transparent keyword baseline)
- Suggested priority (transparent keyword baseline)
- Knowledge article retrieval using TF-IDF + cosine similarity
- SQLite ticket storage
- Support dashboard with ticket/category/priority summaries
- Human agent review, notes and status updates

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Open the local URL printed by Streamlit.

## Run from an Android phone using GitHub Codespaces
1. Sign in to GitHub in Chrome and create a new **public or private repository**.
2. Upload the contents of this ZIP into the repository (keep the `data` folder).
3. Open the repository page, tap **Code** → **Codespaces** → **Create codespace on main**.
4. In the Codespaces terminal, run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py --server.address 0.0.0.0
   ```
5. Open the **Ports** tab, find port `8501`, and open its forwarded address in the browser.
   If asked, make the port visibility private.

## Demo scenarios
Try these fictional tickets:
- "Office Wi-Fi disconnects every few minutes and I cannot access the internet."
- "My laptop screen flickers and the keyboard is not responding."
- "I forgot my password and my account is locked."
- "Outlook is not sending emails and attachments remain stuck."

## Be accurate in your viva
This prototype currently uses:
- Rule-based keyword matching for category and priority suggestions.
- TF-IDF vectorisation and cosine similarity for knowledge article retrieval.
- SQLite for storing tickets.

It does **not** currently use a trained ML classifier, an LLM, live company systems, or production-grade authentication. Describe those as future enhancements, not completed features.

## Project structure
```
NexusAI_Prototype/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── knowledge_base.csv
```
