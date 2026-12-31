"""Theme and responsive CSS overrides kept separate from app logic."""


def theme_css(theme: str) -> str:
    dark = str(theme or "light").lower() == "dark"
    if dark:
        return """
        <style>
        .stApp { background: #0f172a !important; color: #e5e7eb !important; }
        section[data-testid="stSidebar"] { background: #111827 !important; border-right-color: #334155 !important; }
        section[data-testid="stSidebar"] * { color: #e5e7eb !important; }
        .hero-card, div[data-testid="stExpander"], .metric-card, .file-card, .chat-ai-card {
            background: #1e293b !important; border-color: #475569 !important; color: #e5e7eb !important;
        }
        .collection-card, .status-box, .source-card { background: #172554 !important; border-color: #1e40af !important; color: #dbeafe !important; }
        .main-title, div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p { color: #93c5fd !important; }
        .sub-title, .small-note, .metric-label, label { color: #cbd5e1 !important; }
        .stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div,
        [data-testid="stFileUploader"] section { background: #0f172a !important; color: #e5e7eb !important; border-color: #64748b !important; }
        div[data-baseweb="select"] span { color: #e5e7eb !important; }
        hr { border-color: #475569 !important; }
        </style>
        """
    return """
    <style>
    .stApp { color-scheme: light; }
    </style>
    """


RESPONSIVE_CSS = """
<style>
@media (max-width: 768px) {
    .block-container { padding: 0.75rem 0.75rem 1.5rem !important; }
    .hero-card { margin-bottom: 0.9rem !important; }
    .stButton button, .stDownloadButton button { width: 100% !important; min-height: 2.7rem; }
    div[data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.45rem !important; }
    div[data-testid="stHorizontalBlock"] > div { min-width: min(100%, 150px) !important; }
    .main-title { font-size: 1.28rem !important; }
    .sub-title { font-size: 0.88rem !important; }
    div[data-testid="stExpander"] summary { padding: 0.65rem 0.75rem !important; }
    [data-testid="stDataFrame"] { overflow-x: auto !important; }
}
</style>
"""


ACCESSIBILITY_CSS = """
<style>
/* Keyboard focus, motion, and contrast defaults for WCAG-oriented operation. */
:focus-visible { outline: 3px solid #2563eb !important; outline-offset: 2px !important; }
button, [role="button"], input, textarea, select { min-height: 2.5rem; }
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; transition-duration: 0.01ms !important; }
}
@media (forced-colors: active) {
    * { forced-color-adjust: auto; }
    :focus-visible { outline: 2px solid CanvasText !important; }
}
</style>
"""
