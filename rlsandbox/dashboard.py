"""Generate a self-contained, offline experiment dashboard with actual policy replays."""
import json
from pathlib import Path

def build_dashboard(report,path):
    content=Path(__file__).with_name("dashboard_template.html").read_text(encoding="utf-8")
    payload=json.dumps(report).replace("</","<\\/")
    Path(path).write_text(content.replace("/*REPORT*/",payload),encoding="utf-8")
