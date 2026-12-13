"""
Network Intrusion Detection System - live capture web app (Gradio).

Starts live_nids.LiveMonitor in the background, classifies captured flows with
the trained model in saved_models/, refreshes the tables every 2 seconds, and
can launch the safe test attacks from test_attack.py (127.0.0.1 only).

Run:  .venv\Scripts\python.exe NIDS_Deploy.py   then open http://127.0.0.1:7861
"""

import os
import subprocess
import sys
import threading
import time

import gradio as gr
import pandas as pd

import live_nids

HERE = os.path.dirname(os.path.abspath(__file__))
REFRESH_SECONDS = 2.0

VERDICT_COLORS = {
    "Normal": "#2e7d32",
    "Anomaly": "#b26a00",
}
ATTACK_COLOR = "#c62828"
RULE_COLOR = "#6a1b9a"

FLOW_COLUMNS = ["Time", "Verdict", "Model class", "Confidence", "Recon. error",
                "Source", "Destination", "Proto", "Packets fwd/bwd"]
ALERT_COLUMNS = ["Detected by", "Alert", "Source", "Destination", "Flows", "Dst ports",
                 "Ports", "First seen", "Last seen"]

NMAP_PATHS = [r"C:\Program Files (x86)\Nmap\nmap.exe", r"C:\Program Files\Nmap\nmap.exe"]


def _nmap_path():
    for p in NMAP_PATHS:
        if os.path.exists(p):
            return p
    return None


def _attack_commands():
    py = sys.executable
    script = os.path.join(HERE, "test_attack.py")
    cmds = {}
    nmap = _nmap_path()
    if nmap:
        cmds["Nmap port scan (127.0.0.1, ports 1-1024)"] = [nmap, "-sT", "-p", "1-1024", "-T4", "127.0.0.1"]
    cmds["Python port scan (127.0.0.1, ports 1-1024)"] = [py, script, "scan"]
    cmds["FTP brute force (300 failed logins on port 21)"] = [py, script, "bruteforce"]
    cmds["HTTP flood (10 seconds on port 80)"] = [py, script, "flood"]
    cmds["SQL injection / XSS requests (port 80)"] = [py, script, "webattack"]
    return cmds


class LiveTabState:
    """One monitor and one attack process shared by the whole app."""

    def __init__(self):
        self.model = None
        self.monitor = None
        self.loading = False
        self.lock = threading.Lock()
        self.attack_proc = None
        self.attack_name = None
        self.attack_output = ""

    def ensure_model(self):
        with self.lock:
            if self.model is None:
                self.loading = True
                try:
                    self.model = live_nids.Model()
                finally:
                    self.loading = False
            if self.monitor is None:
                self.monitor = live_nids.LiveMonitor(self.model, quiet=True)
        return self.monitor


STATE = LiveTabState()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _color_for(verdict):
    if verdict.startswith("RULE"):
        return RULE_COLOR
    return VERDICT_COLORS.get(verdict, ATTACK_COLOR)


def _status_html():
    m = STATE.monitor
    if STATE.loading:
        head = "Loading the model (takes a few seconds the first time)..."
    elif m is None or (not m.running and m.reporter is None):
        head = "Not capturing. Pick an interface and press Start."
    elif m.running:
        secs = int(time.time() - m.started_at)
        head = f"Capturing on <b>{m.iface_name}</b> for {secs // 60}m {secs % 60}s"
    else:
        head = "Stopped. The last results are shown below."

    error = ""
    if m is not None and m.error:
        error = f"<div style='color:{ATTACK_COLOR}; margin-top:6px;'>{m.error}</div>"

    counts = ""
    if m is not None and m.reporter is not None:
        c = m.reporter.counts
        total = sum(c.values())
        parts = [f"<span style='margin-right:18px;'>Flows <b>{total}</b></span>"]
        for verdict, n in c.most_common():
            parts.append(f"<span style='margin-right:18px; color:{_color_for(verdict)};'>"
                         f"{verdict} <b>{n}</b></span>")
        rule_hits = sum(1 for k in m.reporter.groups if k[0] == live_nids.RULE_SCAN)
        if rule_hits:
            parts.append(f"<span style='color:{RULE_COLOR};'>Port-scan rule alerts <b>{rule_hits}</b></span>")
        counts = "<div style='margin-top:8px; font-size:15px;'>" + "".join(parts) + "</div>"
        if m.reporter.csv_file:
            counts += (f"<div style='color:#616161; font-size:12px; margin-top:6px;'>"
                       f"{'Saving' if m.running else 'Saved'} every flow to {m.reporter.csv_file.name}</div>")

    return (f"<div style='border-bottom:1px solid #e0e0e0; padding:8px 0 10px 0;'>"
            f"<div style='font-size:16px;'>{head}</div>{error}{counts}</div>")


def _attack_status():
    p = STATE.attack_proc
    if p is None:
        return "No test attack run yet."
    if p.poll() is None:
        return f"Running: {STATE.attack_name} ..."
    last = STATE.attack_output.strip().splitlines()
    tail = last[-1] if last else ""
    return f"Finished: {STATE.attack_name}. {tail}"


def refresh():
    m = STATE.monitor
    if m is None or m.reporter is None:
        empty_flows = pd.DataFrame(columns=FLOW_COLUMNS)
        return (_status_html(), pd.DataFrame(columns=ALERT_COLUMNS), empty_flows, empty_flows,
                _attack_status())
    with m.reporter.lock:
        flagged = list(m.reporter.recent_flagged)
        latest = list(m.reporter.recent_flows)
    alerts = m.reporter.alert_rows()
    return (
        _status_html(),
        pd.DataFrame(alerts, columns=ALERT_COLUMNS),
        pd.DataFrame(flagged, columns=FLOW_COLUMNS),
        pd.DataFrame(latest, columns=FLOW_COLUMNS),
        _attack_status(),
    )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
def start_capture(iface):
    monitor = STATE.ensure_model()
    if monitor.running:
        monitor.stop()
    monitor.start(iface)
    return refresh()


def stop_capture():
    if STATE.monitor is not None:
        STATE.monitor.stop()
    return refresh()


def run_attack(name):
    cmds = _attack_commands()
    if name not in cmds:
        return "Pick an attack first."
    if STATE.attack_proc is not None and STATE.attack_proc.poll() is None:
        return f"Still running: {STATE.attack_name}. Wait for it to finish."

    STATE.attack_name = name
    STATE.attack_output = ""
    STATE.attack_proc = subprocess.Popen(cmds[name], cwd=HERE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)

    def collect(proc):
        out, _ = proc.communicate()
        STATE.attack_output = out or ""

    threading.Thread(target=collect, args=(STATE.attack_proc,), daemon=True).start()

    note = ""
    m = STATE.monitor
    if m is None or not m.running or "loopback" not in (m.iface_name or "").lower():
        note = " Note: the attacks target 127.0.0.1, so they only show up while capturing on Loopback."
    return f"Running: {name} ...{note}"


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def build_page():
    """Call inside a gr.Blocks context."""
    try:
        choices = live_nids.list_interfaces()
    except Exception as e:
        choices = [("Loopback, 127.0.0.1", "\\Device\\NPF_Loopback")]
        print(f"Could not list interfaces ({e}). Is Npcap installed?")
    attack_names = list(_attack_commands().keys())

    gr.Markdown(
        "Captures packets on this computer, groups them into flows, and classifies each flow with "
        "the trained model. **Model** alerts come from the XGBoost classifier and the autoencoder. "
        "**Rule** alerts come from a simple check (one source hitting 20+ ports within 10 seconds), "
        "not from the model."
    )
    with gr.Row():
        iface = gr.Dropdown(choices=choices, value=choices[0][1], label="Interface", scale=3)
        start_btn = gr.Button("Start capture", variant="primary", scale=1)
        stop_btn = gr.Button("Stop", scale=1)

    status = gr.HTML(_status_html())

    alerts = gr.Dataframe(value=pd.DataFrame(columns=ALERT_COLUMNS), label="Alerts (grouped by source and destination)",
                          interactive=False, wrap=True, max_height=300)
    flagged = gr.Dataframe(value=pd.DataFrame(columns=FLOW_COLUMNS), label="Flagged flows (newest first)",
                           interactive=False, max_height=360)
    with gr.Accordion("All recent flows, including normal ones", open=False):
        latest = gr.Dataframe(value=pd.DataFrame(columns=FLOW_COLUMNS), label="Last 40 flows",
                              interactive=False, max_height=360)

    with gr.Accordion("Test attacks against this computer (127.0.0.1 only)", open=True):
        gr.Markdown("Start the capture on **Loopback** first, then run an attack and watch the alerts.")
        with gr.Row():
            attack = gr.Dropdown(choices=attack_names, value=attack_names[0], label="Attack", scale=3)
            attack_btn = gr.Button("Run attack", scale=1)
        attack_status = gr.Markdown(_attack_status())

    outputs = [status, alerts, flagged, latest, attack_status]
    start_btn.click(start_capture, inputs=iface, outputs=outputs)
    stop_btn.click(stop_capture, outputs=outputs)
    attack_btn.click(run_attack, inputs=attack, outputs=attack_status)

    timer = gr.Timer(REFRESH_SECONDS)
    timer.tick(refresh, outputs=outputs)


def create_app():
    with gr.Blocks(title="Network Intrusion Detection") as demo:
        gr.Markdown("# Network Intrusion Detection")
        build_page()
    demo.theme = gr.themes.Default(neutral_hue="gray")
    demo.css = ".gradio-container { max-width: 1200px !important; margin: auto; }"
    return demo


if __name__ == "__main__":
    print("Open http://127.0.0.1:7861 in your browser (Ctrl+C to stop)")
    create_app().launch(server_name="127.0.0.1", server_port=7861, share=False)
