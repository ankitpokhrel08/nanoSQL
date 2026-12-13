"""nanoSQL web app (M6): connect a database, ask in plain English, get the answer and SQL you can copy.

    streamlit run src/nanosql/app/web.py            # from the repo root (theme: .streamlit/config.toml)

Connect by uploading a SQLite file or pasting a Postgres / MySQL URL. Every query runs read-only (see db.py for the
safety layers). The SQL shown is the exact query that ran, already in the database's own dialect, so it can be pasted
into that database as is.

Model: Qwen2.5-Coder-1.5B + our LoRA (base model read from the adapter). NANOSQL_ADAPTER points at another LoRA dir.

NANOSQL_HOSTED=1 is the public demo (Hugging Face Space): demo databases from NANOSQL_DEMOS plus SQLite upload, no
connection URLs (a public server should not open connections to hosts its visitors type in), voting off by default
because the Space runs on CPU, and one question at a time.
"""

import hashlib
import html
import json
import os
import tempfile
import threading
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from nanosql.app.db import open_db
from nanosql.paths import ARTIFACTS, RUNS_DIR

ADAPTER = os.environ.get("NANOSQL_ADAPTER", str(RUNS_DIR / "anyschema" / "coder15_rl" / "adapter"))
HOSTED = os.environ.get("NANOSQL_HOSTED") == "1"
DEMOS = Path(os.environ.get("NANOSQL_DEMOS", ARTIFACTS / "demo"))
DEMO_INFO = {  # file stem -> (name shown, what is in it)
    "coffee_chain": ("Coffee chain", "stores, baristas, products, customers and sales"),
    "library": ("Library", "books, authors, members and loans"),
    "online_shop": ("Online shop", "customers, orders, products, employees, departments (seen in training)"),
}
MAX_UPLOAD_MB = 50  # hosted only
UPLOADS = Path(tempfile.gettempdir()) / "nanosql_uploads" if HOSTED else ARTIFACTS / "app" / "uploads"
VOTES = 8
REFUSED = ("only SELECT", "not allowed", "exactly one statement", "function not allowed", "not authorized")

st.set_page_config(page_title="nanoSQL", layout="centered", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# design tokens
#   paper #FFFFFF  ink #14161A  graphite #5B6270  rule #E6E8EC  slate #F6F7F9  ledger teal #0B6E66  error #B42318
#   display: Bricolage Grotesque (wordmark, headings only)  body: IBM Plex Sans  data: IBM Plex Mono
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --paper: #FFFFFF; --ink: #14161A; --graphite: #5B6270; --rule: #E6E8EC; --slate: #F6F7F9;
  --teal: #0B6E66; --teal-wash: #E7F2F1; --error: #B42318; --error-wash: #FEF3F2;
  --display: 'Bricolage Grotesque', 'IBM Plex Sans', system-ui, sans-serif;
  --body: 'IBM Plex Sans', system-ui, sans-serif;
  --mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea { font-family: var(--body); }
.stApp { background: var(--paper); color: var(--ink); }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbarActions"], [data-testid="stStatusWidget"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 880px; padding-top: 2.6rem; padding-bottom: 7rem; }

/* sidebar: a quiet panel, separated by one rule */
section[data-testid="stSidebar"] { background: var(--slate); border-right: 1px solid var(--rule); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
.ns-wordmark { font-family: var(--display); font-weight: 700; font-size: 1.7rem; letter-spacing: -0.03em; line-height: 1; margin: 0; }
.ns-wordmark span { color: var(--teal); }
.ns-tagline { color: var(--graphite); font-size: 0.86rem; margin: 0.35rem 0 1.4rem; }
.ns-label { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--graphite); margin: 1.3rem 0 0.5rem; }
.ns-conn { border: 1px solid var(--rule); background: var(--paper); border-radius: 10px; padding: 0.7rem 0.85rem; font-size: 0.86rem; }
.ns-conn b { font-weight: 600; }
.ns-conn .ns-mono { font-family: var(--mono); font-size: 0.78rem; color: var(--graphite); word-break: break-all; }
.ns-warn { border-left: 3px solid #B54708; background: #FFFAEB; color: #7A2E0E; padding: 0.55rem 0.7rem; border-radius: 0 8px 8px 0; font-size: 0.8rem; margin-top: 0.6rem; }
.ns-table { font-family: var(--mono); font-size: 0.78rem; line-height: 1.55; color: var(--ink); margin: 0 0 0.55rem; }
.ns-table b { font-weight: 500; color: var(--teal); }
.ns-table span { color: var(--graphite); }

/* page head */
.ns-head { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
           border-bottom: 1px solid var(--rule); padding-bottom: 0.9rem; margin-bottom: 1.6rem; }
.ns-head h1 { font-family: var(--display); font-weight: 500; font-size: 1.55rem; letter-spacing: -0.02em; margin: 0; padding: 0; }
.ns-pill { font-family: var(--mono); font-size: 0.72rem; color: var(--teal); background: var(--teal-wash);
           border-radius: 999px; padding: 0.2rem 0.65rem; white-space: nowrap; }

/* empty state */
.ns-empty h2 { font-family: var(--display); font-weight: 700; font-size: 2.6rem; line-height: 1.05; letter-spacing: -0.035em; margin: 2.5rem 0 1rem; }
.ns-empty h2 em { font-style: normal; color: var(--teal); }
.ns-empty p { color: var(--graphite); font-size: 1rem; max-width: 34rem; }
.ns-facts { margin-top: 2rem; border-top: 1px solid var(--rule); }
.ns-fact { display: grid; grid-template-columns: 11rem 1fr; gap: 1rem; padding: 0.85rem 0; border-bottom: 1px solid var(--rule); font-size: 0.92rem; }
.ns-fact b { font-weight: 600; }
.ns-fact span { color: var(--graphite); }

/* a question */
.ns-q { font-family: var(--display); font-weight: 500; font-size: 1.22rem; letter-spacing: -0.01em; line-height: 1.35; margin: 2.2rem 0 0.8rem; }
.ns-q::before { content: "Q"; font-family: var(--mono); font-size: 0.7rem; font-weight: 500; color: var(--paper); background: var(--ink);
                border-radius: 4px; padding: 0.1rem 0.35rem; margin-right: 0.6rem; vertical-align: 0.2rem; }

/* the query card: SQL panel + facts footer (signature) */
div[class*="st-key-card-"] { border: 1px solid var(--rule); border-radius: 14px; padding: 0.35rem 0.35rem 0.8rem; background: var(--paper); }
div[class*="st-key-card-"] [data-testid="stCode"] pre, div[class*="st-key-card-"] [data-testid="stCodeBlock"] pre {
  background: var(--slate) !important; border-radius: 10px; font-family: var(--mono) !important; font-size: 0.86rem; }
div[class*="st-key-card-"] code { font-family: var(--mono) !important; }
.ns-meta { font-family: var(--mono); font-size: 0.74rem; color: var(--graphite); padding-left: 0.5rem; }
.ns-meta i { font-style: normal; color: var(--teal); }
.ns-meta i::before { content: ""; display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--teal); margin-right: 0.35rem; vertical-align: 0.1rem; }
.ns-err { margin: 0.4rem 0.5rem 0; border-left: 3px solid var(--error); background: var(--error-wash); color: var(--error);
          padding: 0.6rem 0.8rem; border-radius: 0 8px 8px 0; font-size: 0.88rem; }
.ns-err code { font-family: var(--mono); font-size: 0.8rem; color: var(--error); background: transparent; }
.ns-note { color: var(--graphite); font-size: 0.8rem; padding: 0.3rem 0.5rem 0; }

/* chat input: a plain field with one rule */
[data-testid="stChatInput"] > div { border-radius: 12px !important; border: 1px solid var(--rule) !important; background: var(--paper) !important; }
[data-testid="stChatInput"] > div:focus-within { border-color: var(--teal) !important; box-shadow: 0 0 0 3px var(--teal-wash) !important; }
[data-testid="stChatInput"] textarea, [data-testid="stChatInput"] textarea:focus { border: 0 !important; outline: none !important; box-shadow: none !important; background: transparent !important; }
[data-testid="stBottom"] > div { background: var(--paper); }
:focus-visible { outline: 2px solid var(--teal) !important; outline-offset: 2px; }
@media (max-width: 640px) {
  .ns-empty h2 { font-size: 2rem; }
  .ns-fact { grid-template-columns: 1fr; gap: 0.2rem; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# model + database
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_engine(adapter: str):
    if adapter.endswith(".gguf"):  # merged 8-bit model (hosted demo): a local file or "user/repo/file.gguf" on the Hub
        from nanosql.app.engine import GgufEngine

        if not Path(adapter).exists():
            from huggingface_hub import hf_hub_download

            repo, name = adapter.rsplit("/", 1)
            adapter = hf_hub_download(repo, name)
        threads = int(os.environ.get("NANOSQL_THREADS", 0)) or None
        return GgufEngine(adapter, threads=threads)
    from nanosql.app.engine import Engine

    return Engine(None, adapter)  # base model read from the adapter


@st.cache_resource(show_spinner=False)
def model_lock():
    """One question at a time: visitors share one model, and generation already uses every CPU core."""
    return threading.Lock()


def demos() -> list[Path]:
    return sorted(DEMOS.glob("*.sqlite")) if DEMOS.is_dir() else []


def demo_name(p: Path) -> str:
    return DEMO_INFO.get(p.stem, (p.stem.replace("_", " ").capitalize(), ""))[0]


def connect(target: str, label: str):
    try:
        db = open_db(target)
        db.schema()  # read it now: a bad URL or a file that isn't SQLite fails here, not on the first question
    except Exception as e:  # show the reason, keep the app usable
        st.session_state.conn_error = f"Could not connect: {str(e).splitlines()[0] if str(e) else type(e).__name__}"
        return
    st.session_state.update(db=db, db_label=label, messages=[], conn_error=None)


def save_upload(f) -> Path:
    data = f.getvalue()
    UPLOADS.mkdir(parents=True, exist_ok=True)
    p = UPLOADS / f"{hashlib.sha256(data).hexdigest()[:16]}.sqlite"
    if not p.exists():
        p.write_bytes(data)
    return p


def copy_button(text: str):
    """A real button that copies the SQL (Clipboard API, with a fallback for browsers that block it in iframes)."""
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(f"""
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@500&display=swap" rel="stylesheet">
<style>
  body {{ margin: 0; display: flex; justify-content: flex-end; }}
  button {{ font: 500 13px 'IBM Plex Sans', system-ui, sans-serif; color: #FFFFFF; background: #14161A; border: 0;
           border-radius: 8px; padding: 7px 14px; cursor: pointer; transition: background .15s; }}
  button:hover {{ background: #0B6E66; }}
  button:focus-visible {{ outline: 2px solid #0B6E66; outline-offset: 2px; }}
  button.done {{ background: #0B6E66; }}
</style>
<button id="b" aria-label="Copy SQL to clipboard">Copy SQL</button>
<script>
  const sql = {payload}, b = document.getElementById("b");
  b.onclick = async () => {{
    try {{ await navigator.clipboard.writeText(sql); }}
    catch (e) {{ const t = document.createElement("textarea"); t.value = sql; document.body.appendChild(t);
                t.select(); document.execCommand("copy"); t.remove(); }}
    b.textContent = "Copied"; b.classList.add("done");
    setTimeout(() => {{ b.textContent = "Copy SQL"; b.classList.remove("done"); }}, 1600);
  }};
</script>""", height=38)


def render_answer(m: dict, i: int):
    st.markdown(f'<div class="ns-q">{html.escape(m["question"])}</div>', unsafe_allow_html=True)
    with st.container(key=f"card-{i}"):
        st.code(m["sql"], language="sql", wrap_lines=True)
        left, right = st.columns([5, 1.2], vertical_alignment="center")
        if m["ok"]:
            n = len(m["rows"])
            facts = f'<i>read-only</i> &nbsp;·&nbsp; {m["dialect"]} &nbsp;·&nbsp; {n:,}{"+" if m["truncated"] else ""} ' \
                    f'row{"s" if n != 1 else ""} &nbsp;·&nbsp; {m["seconds"]:.1f} s'
        else:
            facts = f'<i>read-only</i> &nbsp;·&nbsp; {m["dialect"]} &nbsp;·&nbsp; not run'
        left.markdown(f'<div class="ns-meta">{facts}</div>', unsafe_allow_html=True)
        if m["ok"]:  # only a query that ran read-only gets a copy button: never offer a refused DROP for pasting
            with right:
                copy_button(m["sql"])
        if not m["ok"]:
            err = m["error"] or "unknown error"
            if any(r in err for r in REFUSED):
                msg = (f"Refused. This app only reads data, and this query would change or lock it: "
                       f"<code>{html.escape(err)}</code>. Ask a question about the data instead.")
            else:
                msg = (f"This query did not run: <code>{html.escape(err)}</code>. Try rephrasing, or name the "
                       f"table or column you mean.")
            st.markdown(f'<div class="ns-err">{msg}</div>', unsafe_allow_html=True)
        elif m["rows"]:
            import pandas as pd

            st.dataframe(pd.DataFrame(m["rows"], columns=_unique(m["columns"])), hide_index=True,
                         use_container_width=True, height=min(38 + 35 * len(m["rows"]), 420))
            if m["truncated"]:
                st.markdown(f'<div class="ns-note">Showing the first {len(m["rows"]):,} rows. The copied SQL returns '
                            f'all of them.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="ns-note">The query ran and returned no rows.</div>', unsafe_allow_html=True)


def _unique(cols: list[str]) -> list[str]:
    """pandas needs distinct column names (SELECT t1.name, t2.name gives two 'name')."""
    seen, out = {}, []
    for c in cols:
        seen[c] = seen.get(c, 0) + 1
        out.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    return out


# ---------------------------------------------------------------------------
# sidebar: connection, settings, schema
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("db", None)
ss.setdefault("messages", [])
ss.setdefault("conn_error", None)

with st.sidebar:
    st.markdown('<div class="ns-wordmark">nano<span>SQL</span></div>'
                '<div class="ns-tagline">Ask your database in plain English.</div>', unsafe_allow_html=True)
    if ss.db is None:
        st.markdown('<div class="ns-label">Database</div>', unsafe_allow_html=True)
        options = (["Demo"] if demos() else []) + ["SQLite file"] + ([] if HOSTED else ["Connection URL"])
        how = st.segmented_control("Connect with", options, default=options[0], label_visibility="collapsed")
        if how == "Demo":
            pick = st.radio("Demo database", demos(), format_func=demo_name, label_visibility="collapsed")
            if pick is not None:
                st.caption(DEMO_INFO.get(pick.stem, ("", ""))[1])
            if st.button("Open", type="primary", use_container_width=True, disabled=pick is None):
                connect(str(pick), demo_name(pick))
                st.rerun()
        elif how == "SQLite file":
            if HOSTED:
                st.caption("Your own SQLite file, up to 50 MB. It is opened read-only and kept only on this server's "
                           "temporary disk. Don't upload anything private.")
            f = st.file_uploader("SQLite file", type=["sqlite", "sqlite3", "db"], label_visibility="collapsed")
            too_big = HOSTED and f is not None and f.size > MAX_UPLOAD_MB * 1e6
            if too_big:
                st.markdown(f'<div class="ns-warn">This demo takes files up to {MAX_UPLOAD_MB} MB. Run the app '
                            f'locally for bigger databases.</div>', unsafe_allow_html=True)
            if f is not None and not too_big and st.button("Connect", type="primary", use_container_width=True):
                connect(str(save_upload(f)), f.name)
                st.rerun()
        else:
            url = st.text_input("Connection URL", type="password", placeholder="postgresql://user:password@host/db",
                                help="Postgres or MySQL. Use a user that can only read (GRANT SELECT).")
            if st.button("Connect", type="primary", use_container_width=True, disabled=not url):
                connect(url.strip(), url.strip().rsplit("@", 1)[-1])
                st.rerun()
        if ss.conn_error:
            st.markdown(f'<div class="ns-warn">{html.escape(ss.conn_error)}</div>', unsafe_allow_html=True)
    else:
        db = ss.db
        tables = db.tables()
        st.markdown('<div class="ns-label">Connected</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="ns-conn"><b>{html.escape(ss.db_label)}</b><br>'
                    f'<span class="ns-mono">{db.dialect} · {len(tables)} tables<br>read-only</span></div>',
                    unsafe_allow_html=True)
        for w in db.warnings:
            st.markdown(f'<div class="ns-warn">{html.escape(w)}</div>', unsafe_allow_html=True)
        if st.button("Disconnect", use_container_width=True):
            ss.update(db=None, messages=[])
            st.rerun()

        st.markdown('<div class="ns-label">Answers</div>', unsafe_allow_html=True)
        ss.vote = st.toggle("Compare 8 alternatives", value=ss.get("vote", not HOSTED),
                            help="Writes 8 more queries, runs them all, and keeps the result most of them agree on. "
                                 "About 4x slower, noticeably more accurate.")
        if ss.messages and st.button("Clear conversation", use_container_width=True):
            ss.messages = []
            st.rerun()

        st.markdown('<div class="ns-label">Schema</div>', unsafe_allow_html=True)
        st.markdown("".join(f'<div class="ns-table"><b>{html.escape(t)}</b><br><span>{html.escape(", ".join(c))}</span></div>'
                            for t, c in tables.items()), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if ss.db is None and HOSTED:
    st.markdown("""
<div class="ns-empty">
  <h2>Pick a database.<br><em>Ask it anything.</em></h2>
  <p>Open one of the demo databases in the panel on the left, or upload your own SQLite file, then ask questions the
  way you would ask a colleague. The model never saw the coffee chain or the library in training; the online
  shop is the one it was trained on.</p>
  <div class="ns-facts">
    <div class="ns-fact"><b>Read-only</b><span>Queries run in a read-only session. Nothing in the database can change, and a DROP or DELETE is refused.</span></div>
    <div class="ns-fact"><b>Ready to reuse</b><span>Every answer shows the exact query that ran. Copy it into your own tools.</span></div>
    <div class="ns-fact"><b>The model</b><span>Qwen2.5-Coder-1.5B + a LoRA trained with reinforcement learning: about 69% right on databases it has never seen.</span></div>
    <div class="ns-fact"><b>Free CPU</b><span>This demo runs on a small shared CPU with the model stored in 8 bits, so an answer takes a few seconds. The first question also loads the model.</span></div>
  </div>
</div>""", unsafe_allow_html=True)
    st.stop()

if ss.db is None:
    st.markdown("""
<div class="ns-empty">
  <h2>Connect a database.<br><em>Ask it anything.</em></h2>
  <p>Upload a SQLite file or paste a Postgres or MySQL URL in the panel on the left, then ask questions the way you
  would ask a colleague.</p>
  <div class="ns-facts">
    <div class="ns-fact"><b>Read-only</b><span>Queries run in a read-only session. Nothing in your database can change.</span></div>
    <div class="ns-fact"><b>Your dialect</b><span>SQL comes back in SQLite, Postgres or MySQL syntax, matching the database you connected.</span></div>
    <div class="ns-fact"><b>Ready to reuse</b><span>Every answer shows the exact query that ran. Copy it into your own tools.</span></div>
    <div class="ns-fact"><b>Runs locally</b><span>The model runs on this machine. Your schema and data are not sent anywhere.</span></div>
  </div>
</div>""", unsafe_allow_html=True)
    st.stop()

st.markdown(f'<div class="ns-head"><h1>{html.escape(ss.db_label)}</h1>'
            f'<span class="ns-pill">{ss.db.dialect} · read-only</span></div>', unsafe_allow_html=True)

if not ss.messages:
    names = list(ss.db.tables())[:6]
    st.markdown(f'<div class="ns-note" style="padding:0;font-size:.95rem">Ask about '
                f'{html.escape(", ".join(names))}{" and more" if len(ss.db.tables()) > 6 else ""}. '
                f'Name tables or columns when a question could mean several things.</div>', unsafe_allow_html=True)

for i, m in enumerate(ss.messages):
    render_answer(m, i)

question = st.chat_input(f"Ask a question about {ss.db_label}")
if question:
    with st.spinner("Loading the model (first question only)" if "engine_ready" not in ss else "Writing SQL"):
        eng = load_engine(ADAPTER)
        ss.engine_ready = True
    vote = ss.get("vote", not HOSTED)
    with st.spinner("Writing and checking SQL" if vote else "Writing SQL"), model_lock():
        ans = eng.ask(ss.db, question, vote=VOTES if vote else 0)
    r = ans.result
    ss.messages.append({"question": question, "sql": ans.sql, "ok": r.ok, "columns": r.columns,
                        "rows": [tuple(v if isinstance(v, (int, float, str, type(None))) else str(v) for v in row)
                                 for row in r.rows],
                        "truncated": r.truncated, "error": r.error, "seconds": ans.seconds, "dialect": ss.db.dialect})
    st.rerun()
