import streamlit as st
import sqlite3
import pandas as pd
import re
from pathlib import Path
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "nexusai.db"
KB_PATH = APP_DIR / "data" / "knowledge_base.csv"

st.set_page_config(page_title="NexusAI | IT Support", page_icon="🧩", layout="wide")

# ---------- Storage ----------
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                suggested_article TEXT,
                agent_note TEXT
            )
        """)
        conn.commit()

init_db()

# ---------- AI-assisted baseline ----------
CATEGORY_KEYWORDS = {
    "Network": ["wifi", "wi-fi", "internet", "network", "connection", "router", "vpn", "lan"],
    "Hardware": ["laptop", "computer", "keyboard", "mouse", "screen", "monitor", "printer", "battery", "hardware"],
    "Software": ["software", "application", "app", "crash", "install", "update", "error", "program"],
    "Account & Access": ["password", "login", "log in", "account", "locked", "access", "otp", "permission"],
    "Email": ["email", "mailbox", "outlook", "gmail", "inbox", "sending", "attachment"],
}

def classify_category(text):
    t = text.lower()
    scores = {cat: sum(1 for word in words if word in t) for cat, words in CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "Other"

def suggest_priority(text):
    t = text.lower()
    urgent_terms = ["all users", "entire office", "server down", "production down", "security breach", "cannot work", "business stopped"]
    high_terms = ["urgent", "deadline", "multiple users", "blocked", "critical", "not working"]
    if any(term in t for term in urgent_terms):
        return "High"
    if any(term in t for term in high_terms):
        return "Medium"
    return "Low"

@st.cache_data
def load_kb():
    return pd.read_csv(KB_PATH).fillna("")

def retrieve_articles(query, top_n=3):
    kb = load_kb()
    corpus = (kb["title"] + " " + kb["keywords"] + " " + kb["solution"]).tolist()
    if not query.strip() or not corpus:
        return []
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [query])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    order = sims.argsort()[::-1][:top_n]
    results = []
    for idx in order:
        if sims[idx] > 0:
            item = kb.iloc[idx].to_dict()
            item["score"] = float(sims[idx])
            results.append(item)
    return results

# ---------- UI ----------
st.markdown("""
<style>
.stApp {background: #0b1220; color: #f2f6fc;}
[data-testid="stSidebar"] {background: #111d32;}
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.nx-hero {padding: 1.3rem 1.5rem; border: 1px solid #263b5c; border-radius: 18px;
background: linear-gradient(120deg,#142641,#18213b); margin-bottom: 1rem;}
.nx-muted {color:#a8b8d0;}
div[data-testid="stMetric"] {background:#14243d; padding:14px; border-radius:14px; border:1px solid #263b5c;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧩 NexusAI")
    st.caption("Intelligent IT Support & Issue Resolution")
    page = st.radio("Navigate", ["Submit a Ticket", "Support Dashboard", "Knowledge Base", "About the Prototype"])
    st.divider()
    st.caption("AI suggestions are assistive. A human support agent makes the final decision.")

if page == "Submit a Ticket":
    st.markdown('<div class="nx-hero"><h1>How can we help?</h1><p class="nx-muted">Raise an IT issue. NexusAI will organise the request and surface related troubleshooting guidance.</p></div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, 0.75])
    with left:
        with st.form("ticket_form", clear_on_submit=True):
            name = st.text_input("Your name *", placeholder="e.g. Aditi Sharma")
            email = st.text_input("Work email *", placeholder="name@company.com")
            title = st.text_input("Issue title *", placeholder="e.g. Office Wi-Fi keeps disconnecting")
            description = st.text_area("Describe the issue *", height=150, placeholder="What happened? When did it start? Who is affected? What have you tried?")
            submitted = st.form_submit_button("Analyse & Submit Ticket", type="primary", use_container_width=True)
        if submitted:
            if not all([name.strip(), email.strip(), title.strip(), description.strip()]):
                st.error("Please complete all required fields.")
            elif "@" not in email or "." not in email.split("@")[-1]:
                st.error("Please enter a valid email address.")
            else:
                combined = title + " " + description
                category = classify_category(combined)
                priority = suggest_priority(combined)
                matches = retrieve_articles(combined, 1)
                article = matches[0]["title"] if matches else "No close article found"
                with get_conn() as conn:
                    cur = conn.execute("""
                        INSERT INTO tickets (created_at,name,email,title,description,category,priority,status,suggested_article)
                        VALUES (?,?,?,?,?,?,?,?,?)
                    """, (datetime.now().strftime("%Y-%m-%d %H:%M"), name.strip(), email.strip(),
                          title.strip(), description.strip(), category, priority, "Open", article))
                    ticket_id = cur.lastrowid
                    conn.commit()
                st.success(f"Ticket NX-{ticket_id:04d} submitted successfully.")
                st.info(f"Suggested category: **{category}**  |  Suggested priority: **{priority}**")
                if matches:
                    st.markdown("**Related knowledge article**")
                    st.markdown(f"**{matches[0]['title']}** — {matches[0]['solution']}")
                else:
                    st.warning("No matching article found. The support agent should investigate manually.")
    with right:
        st.markdown("### What happens next?")
        st.markdown("""
        1. Your request is saved as a support ticket.
        2. The system suggests a category.
        3. A priority level is recommended.
        4. Similar knowledge articles are retrieved.
        5. A support agent reviews and responds.
        """)
        st.info("Tip: Do not enter passwords, OTPs or other confidential credentials in a ticket.")

elif page == "Support Dashboard":
    st.markdown("## Support Dashboard")
    st.caption("A live view of tickets stored in the prototype database.")
    with get_conn() as conn:
        df = pd.read_sql_query("SELECT * FROM tickets ORDER BY id DESC", conn)
    if df.empty:
        st.info("No tickets yet. Submit a sample ticket to populate the dashboard.")
    else:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total tickets", len(df))
        c2.metric("Open", int((df.status == "Open").sum()))
        c3.metric("High priority", int((df.priority == "High").sum()))
        c4.metric("Categories", int(df.category.nunique()))
        st.divider()
        a,b = st.columns(2)
        with a:
            st.markdown("### Tickets by category")
            st.bar_chart(df["category"].value_counts())
        with b:
            st.markdown("### Tickets by priority")
            st.bar_chart(df["priority"].value_counts())
        st.markdown("### Ticket queue")
        show = df[["id","created_at","title","category","priority","status","suggested_article"]].copy()
        show["Ticket ID"] = show["id"].apply(lambda x: f"NX-{x:04d}")
        show = show.drop(columns=["id"]).rename(columns={
            "created_at":"Created","title":"Issue","category":"Category","priority":"Priority",
            "status":"Status","suggested_article":"Suggested article"
        })
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.markdown("### Agent review")
        selected = st.selectbox("Select ticket", df["id"].tolist(), format_func=lambda x: f"NX-{x:04d} — {df.loc[df.id==x,'title'].iloc[0]}")
        row = df[df.id == selected].iloc[0]
        st.write(f"**Description:** {row.description}")
        st.write(f"**System suggestions:** {row.category} / {row.priority}")
        with st.form("review_form"):
            status = st.selectbox("Update status", ["Open","In Progress","Resolved"], index=["Open","In Progress","Resolved"].index(row.status))
            note = st.text_area("Agent note / resolution", value=row.agent_note or "")
            save = st.form_submit_button("Save agent review")
        if save:
            with get_conn() as conn:
                conn.execute("UPDATE tickets SET status=?, agent_note=? WHERE id=?", (status, note, int(selected)))
                conn.commit()
            st.success("Agent review saved. Refresh the page to see updated metrics.")

elif page == "Knowledge Base":
    st.markdown("## Knowledge Base")
    st.caption("Starter troubleshooting articles used by the retrieval feature.")
    kb = load_kb()
    for _, r in kb.iterrows():
        with st.expander(r["title"]):
            st.caption(f"Category: {r['category']}  |  Keywords: {r['keywords']}")
            st.write(r["solution"])
    query = st.text_input("Try knowledge search", placeholder="e.g. VPN connection failed")
    if query:
        results = retrieve_articles(query, 3)
        if not results:
            st.warning("No sufficiently similar article found.")
        for r in results:
            st.markdown(f"**{r['title']}**  ·  {r['category']}  ·  similarity {r['score']:.2f}")
            st.write(r["solution"])
            st.divider()

else:
    st.markdown("## About NexusAI")
    st.markdown("""
    **NexusAI** is an academic prototype for an AI-assisted IT helpdesk workflow.

    **Current prototype capabilities**
    - Ticket submission and SQLite storage
    - Keyword-based category and priority suggestions
    - TF-IDF + cosine similarity to retrieve related knowledge articles
    - Dashboard for ticket volume, categories and priorities
    - Human agent review and status updates

    **Important limitations**
    - Category and priority suggestions use transparent baseline rules, not a trained production model.
    - Knowledge retrieval is based on text similarity, not a generative AI model.
    - The sample knowledge base is illustrative and should be replaced with verified organisation-specific content.
    - This prototype is not connected to a real company's email, identity system or IT service platform.
    """)
    st.info("For a college demonstration, use fictional sample data only. Do not upload real employee details or credentials.")

st.markdown("---")
st.caption("NexusAI Prototype • Academic demonstration • AI-assisted recommendations with human oversight")
