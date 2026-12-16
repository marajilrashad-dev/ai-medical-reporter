"""
Medical Report Explainer
Upload a lab report / prescription (PDF, photo or text) and get a simple,
friendly explanation in English, Urdu or Roman Urdu.
Stack: Streamlit + Groq + pypdf
"""
import base64
import html
import json
import os
import re

import streamlit as st
from groq import Groq
from pypdf import PdfReader

from explain import enrich_findings, norm

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Medical Report Explainer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_TEXT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

LANGS = {
    "English": "English",
    "اردو (Urdu)": "Urdu, written in Urdu script",
    "Roman Urdu": "Roman Urdu (Urdu written with English letters)",
}
LEVELS = {
    "Very simple (like explaining to a child)": "Use very simple everyday words, short sentences and small comparisons. Avoid medical jargon; if you must use a medical word, explain it at once.",
    "Simple": "Use plain, friendly language that a school student can follow. Explain medical terms briefly.",
    "Detailed": "Give a more detailed explanation, using proper medical terms but explaining each one clearly.",
}

SAMPLE_REPORT = """CITY LAB - COMPLETE BLOOD COUNT (CBC) & LIPID PROFILE
Patient: Sample Patient    Age: 35    Sex: Male

Hemoglobin            11.2 g/dL      (13.5 - 17.5)
RBC Count             4.1 million/uL (4.5 - 5.9)
WBC Count             7,800 /uL      (4,500 - 11,000)
Platelets             245,000 /uL    (150,000 - 450,000)
MCV                   78 fL          (80 - 100)
Fasting Blood Sugar   112 mg/dL      (70 - 100)
Total Cholesterol     238 mg/dL      (< 200)
LDL Cholesterol       162 mg/dL      (< 100)
HDL Cholesterol       38 mg/dL       (> 40)
Triglycerides         190 mg/dL      (< 150)
Vitamin D (25-OH)     14 ng/mL       (30 - 100)
"""

# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg,#0f766e 0%,#2563eb 100%); color:#fff;
       padding: 28px 34px; border-radius: 20px; margin-bottom: 18px;}
.hero h1 {margin:0; font-size: 2.1rem; color:#fff;}
.hero p {margin: 6px 0 0 0; font-size: 1.05rem; opacity:.95; color:#fff;}
.steps {display:flex; gap:12px; flex-wrap:wrap; margin: 4px 0 18px 0;}
.step {flex:1; min-width:180px; border:1px solid rgba(128,128,128,.25); border-radius:14px;
       padding:12px 14px; background: rgba(128,128,128,.06);}
.step b {font-size:1.02rem;}
.card {border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:14px 18px;
       margin-bottom:12px; background: rgba(128,128,128,.06);}
.card h4 {margin:0 0 4px 0;}
.badge {display:inline-block; padding:2px 11px; border-radius:999px; font-size:.78rem;
        font-weight:700; letter-spacing:.3px; color:#fff;}
.b-normal {background:#16a34a;} .b-high {background:#dc2626;} .b-low {background:#ea580c;}
.b-abnormal {background:#dc2626;} .b-unknown {background:#6b7280;}
.meta {opacity:.75; font-size:.9rem; margin: 2px 0 6px 0;}
.bar-normal {border-left: 6px solid #16a34a;} .bar-high {border-left: 6px solid #dc2626;}
.bar-low {border-left: 6px solid #ea580c;} .bar-abnormal {border-left: 6px solid #dc2626;}
.bar-unknown {border-left: 6px solid #6b7280;}
.rtl {direction: rtl; text-align: right; font-family:'Noto Nastaliq Urdu','Segoe UI',serif; line-height: 2.2;}
.footer {opacity:.65; font-size:.85rem; text-align:center; margin-top: 30px;}
.stButton>button[kind="primary"] {border-radius: 12px; padding: .6rem 1.2rem; font-weight:700;}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def get_api_key() -> str:
    key = ""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GROQ_API_KEY", "") or st.session_state.get("manual_key", "")


SKIP_WORDS = ("whisper", "guard", "tts", "playai", "orpheus", "embed", "safeguard")
VISION_WORDS = ("scout", "maverick", "vision", "llama-4")
PREFERRED_TEXT = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant"]


@st.cache_data(ttl=600, show_spinner=False)
def list_groq_models(api_key: str):
    """Ask Groq which models this API key can use right now."""
    client = Groq(api_key=api_key)
    return sorted(m.id for m in client.models.list().data)


def split_models(ids):
    chat = [i for i in ids if not any(w in i.lower() for w in SKIP_WORDS)]
    vision = [i for i in chat if any(w in i.lower() for w in VISION_WORDS)]
    return chat, vision


def pick_default(options, wanted):
    if wanted in options:
        return options.index(wanted)
    for w in PREFERRED_TEXT:
        if w in options:
            return options.index(w)
    return 0


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def rtl_wrap(inner: str, lang: str) -> str:
    if lang.startswith("اردو"):
        return f'<div class="rtl">{inner}</div>'
    return inner


def extract_pdf_text(file) -> str:
    reader = PdfReader(file)
    pages = []
    for p in reader.pages:
        try:
            txt = p.extract_text(extraction_mode="layout")  # keeps each table row on one line
        except TypeError:
            txt = p.extract_text()
        pages.append(txt or "")
    return "\n".join(pages).strip()


def image_to_text(client: Groq, file, vision_model: str) -> str:
    data = base64.b64encode(file.getvalue()).decode()
    mime = file.type or "image/jpeg"
    resp = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Transcribe all the text in this medical report image exactly as written, "
                        "keeping test names, values, units and reference ranges in rows. "
                        "Output only the transcription.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                ],
            }
        ],
        temperature=0,
        max_tokens=2500,
    )
    return resp.choices[0].message.content.strip()


ANALYSIS_SYSTEM = """You are a careful, kind health-literacy assistant. You explain medical reports to ordinary people.
You NEVER diagnose, never prescribe medicine or doses, and never replace a doctor.
Only use information found in the report. If something is missing, say so instead of guessing.
Return ONLY valid JSON (no markdown) with exactly this shape:
{
 "report_type": "short name of the report, e.g. Complete Blood Count",
 "overall_summary": "3-5 sentence plain summary of the whole report",
 "urgency": "routine" | "soon" | "urgent",
 "urgency_reason": "one sentence why",
 "findings": [
   {"name": "test name", "value": "value with unit", "reference_range": "range or empty",
    "status": "normal" | "high" | "low" | "abnormal" | "unknown",
    "explanation": "what this test measures and what this result may mean, in 1-2 sentences",
    "evidence": "the EXACT line copied from the report text that this finding is based on (never translate it)",
    "reasoning": "1-2 sentences: why you gave this status, comparing the value with the range",
    "confidence": "high" | "medium" | "low"}
 ],
 "good_news": ["things that look healthy"],
 "questions_for_doctor": ["4-6 useful questions the person can ask their doctor"],
 "lifestyle_tips": ["4-6 general, safe lifestyle tips related to the results (food, sleep, activity), not medicines"],
 "glossary": [{"term": "medical word used", "meaning": "simple meaning"}]
}
Use "urgent" only if values are dangerously far outside range or the report itself flags critical values.
All text values must be written in the requested language and reading level; keep JSON keys and the
status/urgency words in English."""


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def analyze(client: Groq, model: str, report_text: str, lang_key: str, level_key: str) -> dict:
    user_msg = (
        f"Language: {LANGS[lang_key]}\n"
        f"Reading level: {LEVELS[level_key]}\n\n"
        f"REPORT TEXT:\n{report_text[:12000]}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": ANALYSIS_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
        max_tokens=4000,
    )
    return parse_json(resp.choices[0].message.content)


def chat_answer(client: Groq, model: str, history: list, report_text: str, lang_key: str, level_key: str) -> str:
    system = (
        "You are a kind assistant helping a person understand their medical report. "
        "Answer ONLY from the report below and general health knowledge. Do not diagnose, "
        "do not prescribe medicines or doses. For anything serious, advise seeing a doctor. "
        f"Reply in: {LANGS[lang_key]}. {LEVELS[level_key]} Keep answers short.\n\n"
        f"REPORT:\n{report_text[:10000]}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}] + history,
        temperature=0.3,
        max_tokens=800,
    )
    return resp.choices[0].message.content


def to_markdown(r: dict) -> str:
    lines = [f"# {r.get('report_type', 'Medical Report')} - Explained", "", "## Summary", r.get("overall_summary", ""), ""]
    lines.append(f"**Urgency:** {r.get('urgency', '')} - {r.get('urgency_reason', '')}\n")
    lines.append("## Key findings")
    for f in r.get("findings", []):
        lines.append(
            f"- **{f.get('name')}**: {f.get('value')} (range: {f.get('reference_range') or 'n/a'}) "
            f"[{f.get('status')}] - {f.get('explanation')}"
        )
    for title, key in [("Good news", "good_news"), ("Questions to ask your doctor", "questions_for_doctor"), ("Lifestyle tips", "lifestyle_tips")]:
        lines += ["", f"## {title}"] + [f"- {x}" for x in r.get(key, [])]
    lines += ["", "## Glossary"] + [f"- **{g.get('term')}**: {g.get('meaning')}" for g in r.get("glossary", [])]
    lines += ["", "---", "This explanation is for education only and is not medical advice. Please consult your doctor."]
    return "\n".join(lines)


def html_list(items, lang) -> str:
    inner = "".join(f"<li style='margin-bottom:6px'>{esc(i)}</li>" for i in items)
    return rtl_wrap(f"<ul>{inner}</ul>", lang)


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    lang_key = st.selectbox("Language", list(LANGS.keys()))
    level_key = st.selectbox("How should I explain?", list(LEVELS.keys()), index=0)

    if not get_api_key():
        st.warning("No Groq API key found.")
        st.text_input("Groq API key", type="password", key="manual_key", help="Get a free key at console.groq.com")

    with st.expander("🤖 AI model", expanded=False):
        chat_models, vision_models = [], []
        _key = get_api_key()
        if _key:
            try:
                chat_models, vision_models = split_models(list_groq_models(_key))
            except Exception as e:
                st.caption(f"Could not load the model list ({e}). You can type model names instead.")
        else:
            st.caption("Add your API key to see the models available to you.")

        if chat_models:
            text_model = st.selectbox(
                "Model that explains the report",
                chat_models,
                index=pick_default(chat_models, DEFAULT_TEXT_MODEL),
                help="Bigger models are usually more accurate; smaller ones are faster.",
            )
        else:
            text_model = st.text_input("Model that explains the report", DEFAULT_TEXT_MODEL)

        if vision_models:
            vision_model = st.selectbox(
                "Model that reads photos",
                vision_models,
                index=pick_default(vision_models, DEFAULT_VISION_MODEL),
            )
        else:
            vision_model = st.text_input("Model that reads photos", DEFAULT_VISION_MODEL)
            if chat_models:
                st.caption("No photo-reading model was found for your key. PDF and pasted text still work.")

        if st.button("🔄 Refresh model list"):
            list_groq_models.clear()
            st.rerun()

    st.markdown("---")
    st.markdown("🔒 **Privacy**\n\nYour report is sent only to the AI model to create the explanation. This app does not store it.")
    st.markdown("---")
    st.caption("⚠️ Educational tool. Not a doctor. Not a diagnosis.")

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>🩺 Medical Report Explainer</h1>
  <p>Upload your medical report and understand it in simple words - in English, اردو or Roman Urdu.</p>
</div>
<div class="steps">
  <div class="step"><b>1️⃣ Add report</b><br>PDF, photo or pasted text</div>
  <div class="step"><b>2️⃣ Choose language</b><br>Pick it from the sidebar</div>
  <div class="step"><b>3️⃣ Get explanation</b><br>Findings, tips and questions</div>
  <div class="step"><b>4️⃣ Ask follow-ups</b><br>Chat about your report</div>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Input
# ------------------------------------------------------------------
mode = st.radio("How do you want to add your report?", ["📄 Upload file", "✍️ Paste text", "🧪 Try a sample"], horizontal=True)

uploaded, pasted = None, ""
if mode.startswith("📄"):
    uploaded = st.file_uploader("Upload a PDF or a clear photo of your report", type=["pdf", "png", "jpg", "jpeg"])
elif mode.startswith("✍️"):
    pasted = st.text_area("Paste the text of your report here", height=220, placeholder="Hemoglobin 11.2 g/dL (13.5 - 17.5) ...")
else:
    st.info("A sample blood & cholesterol report will be used so you can see how the app works.")
    with st.expander("Preview sample report"):
        st.code(SAMPLE_REPORT)

go = st.button("✨ Explain my report", type="primary", use_container_width=True)

if go:
    api_key = get_api_key()
    if not api_key:
        st.error("Please add your Groq API key in the sidebar (or in Streamlit secrets).")
        st.stop()
    client = Groq(api_key=api_key)
    try:
        with st.status("Working on your report...", expanded=True) as status:
            st.write("📥 Reading your report...")
            if mode.startswith("📄"):
                if uploaded is None:
                    st.error("Please upload a file first.")
                    st.stop()
                if uploaded.type == "application/pdf":
                    report_text = extract_pdf_text(uploaded)
                    if len(report_text) < 30:
                        st.error("This PDF looks like a scan with no text. Please upload it as a photo (JPG/PNG) instead.")
                        st.stop()
                else:
                    st.write("👁️ Reading the photo...")
                    report_text = image_to_text(client, uploaded, vision_model)
            elif mode.startswith("✍️"):
                report_text = pasted.strip()
                if len(report_text) < 20:
                    st.error("Please paste your report text first.")
                    st.stop()
            else:
                report_text = SAMPLE_REPORT

            st.write("🧠 Explaining it in simple words...")
            result = enrich_findings(analyze(client, text_model, report_text, lang_key, level_key), report_text)
            st.session_state.update(result=result, report_text=report_text, lang_used=lang_key, level_used=level_key, chat=[], models=(text_model, vision_model))
            status.update(label="Done! Your explanation is ready 👇", state="complete", expanded=False)
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.caption("Check your API key and internet connection, or choose a different model in the sidebar (🤖 AI model).")
        st.stop()

# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
res = st.session_state.get("result")
if res:
    lang = st.session_state.get("lang_used", "English")
    findings = res.get("findings", [])
    n_ok = sum(1 for f in findings if f.get("status") == "normal")
    n_bad = sum(1 for f in findings if f.get("status") in ("high", "low", "abnormal"))

    st.markdown(f"## 📋 {esc(res.get('report_type', 'Your report'))}")

    urgency = res.get("urgency", "routine")
    reason = res.get("urgency_reason", "")
    if urgency == "urgent":
        st.error(f"🚨 **Please see a doctor soon.** {reason}")
    elif urgency == "soon":
        st.warning(f"🟠 **Worth discussing with your doctor.** {reason}")
    else:
        st.success(f"🟢 **Looks routine.** {reason}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Tests checked", len(findings))
    c2.metric("Normal ✅", n_ok)
    c3.metric("Need attention ⚠️", n_bad)

    tab_sum, tab_find, tab_xai, tab_doc, tab_tips, tab_chat, tab_dl = st.tabs(
        ["📝 Summary", "🔬 Key findings", "🔍 How the AI decided", "👨‍⚕️ Ask your doctor", "🥗 Healthy tips", "💬 Ask a question", "⬇️ Download"]
    )

    with tab_sum:
        st.markdown(f'<div class="card">{rtl_wrap(esc(res.get("overall_summary", "")), lang)}</div>', unsafe_allow_html=True)
        if res.get("good_news"):
            st.markdown("#### 🌟 Good news")
            st.markdown(html_list(res["good_news"], lang), unsafe_allow_html=True)
        if res.get("glossary"):
            with st.expander("📖 Medical words explained"):
                for g in res["glossary"]:
                    st.markdown(rtl_wrap(f"<b>{esc(g.get('term'))}</b>: {esc(g.get('meaning'))}", lang), unsafe_allow_html=True)

    with tab_find:
        filt = st.radio("Show", ["All", "Needs attention", "Normal"], horizontal=True, key="filt")
        for f in findings:
            s = f.get("status", "unknown")
            if filt == "Needs attention" and s not in ("high", "low", "abnormal"):
                continue
            if filt == "Normal" and s != "normal":
                continue
            rng = f.get("reference_range") or "n/a"
            if f.get("agree") is False:
                chip = "⚠️ AI and rule check differ - please verify"
            elif f.get("rule_status") not in (None, "n/a"):
                chip = "✅ Checked against the range"
            else:
                chip = "🤖 AI reading only"
            st.markdown(
                f"""<div class="card bar-{esc(s)}">
<h4>{esc(f.get('name'))} &nbsp;<span class="badge b-{esc(s)}">{esc(s.upper())}</span></h4>
<div class="meta">Your value: <b>{esc(f.get('value'))}</b> &nbsp;|&nbsp; Normal range: {esc(rng)} &nbsp;|&nbsp; {chip}</div>
{rtl_wrap(esc(f.get('explanation')), lang)}
</div>""",
                unsafe_allow_html=True,
            )
            with st.expander("🔍 Why did the AI say this?"):
                conf = esc(f.get("confidence", "n/a")).upper()
                st.markdown(rtl_wrap(esc(f.get("reasoning", "No reasoning given.")), lang), unsafe_allow_html=True)
                ev = f.get("evidence", "")
                if ev:
                    mark = "✅ found in your report" if f.get("evidence_found") else "⚠️ could not be matched to your report"
                    st.markdown(f"**Evidence from your report:** `{ev}`  \n{mark}")
                st.caption(
                    f"AI said: {f.get('ai_status')}  |  Rule check: {f.get('rule_status')}  |  AI confidence: {conf}"
                )

    with tab_xai:
        st.markdown("### 🔍 How did the AI reach these answers?")
        st.markdown(
            """<div class="steps">
<div class="step"><b>1️⃣ Read</b><br>Text is taken from your file (PDF text or photo reading)</div>
<div class="step"><b>2️⃣ Extract</b><br>AI lists each test, value and normal range</div>
<div class="step"><b>3️⃣ Check</b><br>Plain Python compares each value with its range</div>
<div class="step"><b>4️⃣ Prove</b><br>AI must quote the exact line from your report</div>
<div class="step"><b>5️⃣ Explain</b><br>Simple words in your language, no diagnosis</div>
</div>""",
            unsafe_allow_html=True,
        )
        total = len(findings)
        n_rule = sum(1 for f in findings if f.get("rule_status") not in (None, "n/a"))
        n_ev = sum(1 for f in findings if f.get("evidence_found"))
        n_dis = sum(1 for f in findings if f.get("agree") is False)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Findings", total)
        m2.metric("Checked by rule", f"{n_rule}/{total}")
        m3.metric("Evidence found", f"{n_ev}/{total}")
        m4.metric("AI vs rule differ", n_dis)
        if n_dis:
            st.warning("In some rows the AI and the rule check gave different answers. The rule result is shown, but please verify with your doctor.")

        st.markdown("#### 🧾 Verification table")
        import pandas as pd

        rows = [
            {
                "Test": f.get("name"),
                "Value": f.get("value"),
                "Normal range": f.get("reference_range") or "n/a",
                "AI said": f.get("ai_status"),
                "Rule check": f.get("rule_status"),
                "Agree?": "n/a" if f.get("agree") is None else ("yes" if f.get("agree") else "NO"),
                "Evidence in report?": "yes" if f.get("evidence_found") else "no",
                "AI confidence": f.get("confidence", "n/a"),
            }
            for f in findings
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("#### 📄 Evidence highlighted in your report")
        st.caption("🟩 normal   🟥 high / abnormal   🟧 low   ⬜ not used")
        colors = {"normal": "#16a34a", "high": "#dc2626", "abnormal": "#dc2626", "low": "#ea580c", "unknown": "#6b7280"}
        ev_map = [(norm(f.get("evidence", "")), f.get("status", "unknown")) for f in findings if f.get("evidence_found")]
        out = []
        for line in st.session_state.get("report_text", "").splitlines():
            nl = norm(line)
            col = None
            if len(nl) > 6:
                for ne, st_ in ev_map:
                    if ne and (ne in nl or nl in ne):
                        col = colors.get(st_, "#6b7280")
                        break
            safe = esc(line) or "&nbsp;"
            if col:
                out.append(f'<div style="background:{col}33;border-left:4px solid {col};padding:2px 8px;font-family:monospace;white-space:pre-wrap">{safe}</div>')
            else:
                out.append(f'<div style="padding:2px 12px;font-family:monospace;opacity:.75;white-space:pre-wrap">{safe}</div>')
        st.markdown("".join(out), unsafe_allow_html=True)

        with st.expander("🧭 What this AI can and cannot do"):
            st.markdown(
                "- It **only explains** what is written in your report. It does not diagnose and does not suggest medicines.\n"
                "- Status (high / low / normal) is **double-checked with simple maths**, not only by the AI.\n"
                "- Every finding must **quote a line from your report**, so you can see where it came from.\n"
                "- AI can still make mistakes, especially with blurry photos or unusual report layouts.\n"
                "- A doctor must always confirm the meaning of your results."
            )
            models = st.session_state.get("models")
            if models:
                st.caption(f"Models used: text = {models[0]} | photo reading = {models[1]}")

    with tab_doc:
        st.markdown("Take these questions with you to your appointment:")
        st.markdown(html_list(res.get("questions_for_doctor", []), lang), unsafe_allow_html=True)

    with tab_tips:
        st.markdown("General healthy-living ideas related to your results (not a treatment plan):")
        st.markdown(html_list(res.get("lifestyle_tips", []), lang), unsafe_allow_html=True)

    with tab_chat:
        st.caption("Ask anything about your report, e.g. “What does low hemoglobin mean?”")
        for m in st.session_state.get("chat", []):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        q = st.chat_input("Type your question...")
        if q:
            st.session_state.chat.append({"role": "user", "content": q})
            try:
                client = Groq(api_key=get_api_key())
                ans = chat_answer(
                    client,
                    text_model,
                    st.session_state.chat,
                    st.session_state["report_text"],
                    st.session_state.get("lang_used", lang_key),
                    st.session_state.get("level_used", level_key),
                )
            except Exception as e:
                ans = f"Sorry, I could not answer: {e}"
            st.session_state.chat.append({"role": "assistant", "content": ans})
            st.rerun()

    with tab_dl:
        st.download_button(
            "⬇️ Download explanation (Markdown)",
            to_markdown(res),
            file_name="report_explained.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Download raw data (JSON)",
            json.dumps(res, ensure_ascii=False, indent=2),
            file_name="report_explained.json",
            mime="application/json",
            use_container_width=True,
        )

st.markdown(
    '<div class="footer">⚕️ This tool explains reports for education only. It is not medical advice or a diagnosis. '
    "Always talk to a qualified doctor about your health.</div>",
    unsafe_allow_html=True,
)
