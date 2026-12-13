"""
Live NIDS: capture packets, group them into flows, and classify each flow
with the trained model in saved_models/.

The model was trained on CICIDS2017, whose features come from CICFlowMeter.
This script rebuilds the same 20 features from raw packets:
  - a flow is one TCP/UDP conversation (5-tuple, both directions)
  - "forward" is the side that sent the first packet
  - packet lengths are payload bytes, times are in microseconds
  - idle periods are gaps longer than 5 s inside a flow (CICFlowMeter default)
  - flag columns copy a known CICIDS2017 bug: CICFlowMeter only looked at the
    first packet of a flow, and the SYN and PSH columns came out swapped.
    So "PSH Flag Count" here is 1 when the first packet is a SYN, and
    "ACK Flag Count" is 1 when the first packet has ACK set. Without this the
    model never sees a port scan, because it learned the buggy columns.

Examples:
  python live_nids.py --list-ifaces
  python live_nids.py                       (default interface, e.g. Wi-Fi)
  python live_nids.py --iface loopback      (traffic to 127.0.0.1)
  python live_nids.py --pcap capture.pcap   (offline file instead of live)
"""

import argparse
import csv
import os
import sys
import threading
import time
import warnings
from collections import Counter, defaultdict, deque
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "saved_models")
PREFIX = "trained_nids_model"

IDLE_GAP_US = 5_000_000
ACTIVE_TIMEOUT_S = 120.0
CLOSE_GRACE_S = 1.0

FIN, SYN, RST, PSH, ACK = 0x01, 0x02, 0x04, 0x08, 0x10

RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
MAGENTA = "\033[95m"
DIM = "\033[2m"
RESET = "\033[0m"

RULE_SCAN = "RULE port scan"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, model_dir=MODEL_DIR, prefix=PREFIX):
        import joblib
        import pickle
        import xgboost as xgb

        p = lambda name: os.path.join(model_dir, f"{prefix}_{name}")
        with open(p("features.pkl"), "rb") as f:
            self.features = list(pickle.load(f))
        with open(p("threshold.pkl"), "rb") as f:
            self.threshold = float(pickle.load(f))
        self.scaler = joblib.load(p("scaler.pkl"))
        self.label_encoder = joblib.load(p("label_encoder.pkl"))
        self.classes = [str(c) for c in self.label_encoder.classes_]

        self.xgb = xgb.XGBClassifier()
        self.xgb.load_model(p("xgb.model"))

        self.autoencoder = None
        try:
            import tensorflow as tf
            self.autoencoder = tf.keras.models.load_model(p("autoencoder.h5"), compile=False)
        except Exception as e:
            print(f"Autoencoder not loaded ({e}); anomaly check is off.")

    def predict(self, rows):
        """rows: list of feature dicts. Returns list of result dicts."""
        if not rows:
            return []
        X = pd.DataFrame([[r[f] for f in self.features] for r in rows], columns=self.features)
        if hasattr(self.scaler, "feature_names_in_"):
            Xs = self.scaler.transform(X)
        else:
            Xs = self.scaler.transform(X.values)
        Xs = np.nan_to_num(np.asarray(Xs, dtype=np.float32))

        proba = self.xgb.predict_proba(Xs)
        idx = proba.argmax(axis=1)

        if self.autoencoder is not None:
            recon = self.autoencoder.predict(Xs, verbose=0)
            mse = np.mean((Xs - recon) ** 2, axis=1)
        else:
            mse = np.zeros(len(rows))

        out = []
        for i in range(len(rows)):
            out.append({
                "predicted": self.classes[idx[i]],
                "confidence": float(proba[i, idx[i]]),
                "recon_error": float(mse[i]),
                "is_anomaly": bool(mse[i] > self.threshold),
            })
        return out


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------
def parse_packet(pkt):
    """Pull out what the flow builder needs. Returns None for non TCP/UDP over IPv4."""
    from scapy.layers.inet import IP, TCP, UDP

    if IP not in pkt:
        return None
    ip = pkt[IP]
    ip_total = ip.len if ip.len else len(bytes(ip))
    ip_hdr = ip.ihl * 4 if ip.ihl else 20

    if TCP in pkt:
        l4 = pkt[TCP]
        payload = ip_total - ip_hdr - (l4.dataofs or 5) * 4
        flags = int(l4.flags)
        proto = 6
    elif UDP in pkt:
        l4 = pkt[UDP]
        payload = (l4.len - 8) if l4.len else ip_total - ip_hdr - 8
        flags = 0
        proto = 17
    else:
        return None

    return {
        "ts": float(pkt.time),
        "src": ip.src, "dst": ip.dst,
        "sport": int(l4.sport), "dport": int(l4.dport),
        "proto": proto,
        "payload": max(int(payload), 0),
        "flags": flags,
    }


def _stats(values):
    if len(values) == 0:
        return 0.0, 0.0, 0.0, 0.0
    a = np.asarray(values, dtype=float)
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return float(a.max()), float(a.min()), float(a.mean()), std


class Flow:
    def __init__(self, p):
        self.src, self.sport = p["src"], p["sport"]
        self.dst, self.dport = p["dst"], p["dport"]
        self.proto = p["proto"]
        self.start = self.last = p["ts"]
        self.closing_at = None
        self.times, self.fwd_times, self.bwd_times = [], [], []
        self.fwd_lens, self.bwd_lens = [], []
        self.first_flags = p["flags"]

    def add(self, p):
        forward = (p["src"] == self.src and p["sport"] == self.sport)
        self.times.append(p["ts"])
        if forward:
            self.fwd_times.append(p["ts"])
            self.fwd_lens.append(p["payload"])
        else:
            self.bwd_times.append(p["ts"])
            self.bwd_lens.append(p["payload"])
        self.last = p["ts"]
        if p["flags"] & (FIN | RST) and self.closing_at is None:
            self.closing_at = p["ts"]

    def features(self):
        dur_us = max((self.last - self.start) * 1e6, 1.0)
        dur_s = dur_us / 1e6
        flow_iat = np.diff(self.times) * 1e6 if len(self.times) > 1 else []
        fwd_iat = np.diff(self.fwd_times) * 1e6 if len(self.fwd_times) > 1 else []
        bwd_iat = np.diff(self.bwd_times) * 1e6 if len(self.bwd_times) > 1 else []
        idle = [g for g in flow_iat if g > IDLE_GAP_US]

        fwd_max, _, fwd_mean, fwd_std = _stats(self.fwd_lens)
        flow_iat_max = _stats(flow_iat)[0]
        fwd_iat_max, fwd_iat_min, _, _ = _stats(fwd_iat)
        _, bwd_iat_min, _, _ = _stats(bwd_iat)
        idle_max, idle_min, idle_mean, _ = _stats(idle)

        fwd_bytes = float(sum(self.fwd_lens))
        total_bytes = fwd_bytes + float(sum(self.bwd_lens))
        n_fwd = len(self.fwd_lens)
        n_all = len(self.times)

        return {
            "Destination Port": self.dport,
            "Total Fwd Packets": n_fwd,
            "Total Length of Fwd Packets": fwd_bytes,
            "Fwd Packet Length Max": fwd_max,
            "Fwd Packet Length Mean": fwd_mean,
            "Fwd Packet Length Std": fwd_std,
            "Flow Bytes/s": total_bytes / dur_s,
            "Flow Packets/s": n_all / dur_s,
            "Flow IAT Max": flow_iat_max,
            "Fwd IAT Max": fwd_iat_max,
            "Fwd IAT Min": fwd_iat_min,
            "Bwd IAT Min": bwd_iat_min,
            "Fwd Packets/s": n_fwd / dur_s,
            "PSH Flag Count": int(bool(self.first_flags & SYN)),
            "ACK Flag Count": int(bool(self.first_flags & ACK)),
            "Subflow Fwd Bytes": fwd_bytes,
            "act_data_pkt_fwd": sum(1 for l in self.fwd_lens if l > 0),
            "Idle Mean": idle_mean,
            "Idle Max": idle_max,
            "Idle Min": idle_min,
        }

    def describe(self):
        proto = {6: "TCP", 17: "UDP"}.get(self.proto, str(self.proto))
        return f"{self.src}:{self.sport} -> {self.dst}:{self.dport} {proto}"


class FlowTable:
    def __init__(self, idle_timeout):
        self.idle_timeout = idle_timeout
        self.flows = {}
        self.lock = threading.Lock()

    def add(self, p):
        key = (p["src"], p["sport"], p["dst"], p["dport"], p["proto"])
        rkey = (p["dst"], p["dport"], p["src"], p["sport"], p["proto"])
        finished = []
        with self.lock:
            k = key if key in self.flows else rkey if rkey in self.flows else None
            if k is not None:
                f = self.flows[k]
                too_long = p["ts"] - f.start > ACTIVE_TIMEOUT_S
                closed = f.closing_at is not None and p["ts"] - f.closing_at > CLOSE_GRACE_S
                if too_long or closed:
                    finished.append(self.flows.pop(k))
                    k = None
            if k is None:
                k = key
                self.flows[k] = Flow(p)
            self.flows[k].add(p)
        return finished

    def expire(self, now, everything=False):
        done = []
        with self.lock:
            for k, f in list(self.flows.items()):
                if (everything
                        or now - f.last > self.idle_timeout
                        or now - f.start > ACTIVE_TIMEOUT_S
                        or (f.closing_at is not None and now - f.closing_at > CLOSE_GRACE_S)):
                    done.append(self.flows.pop(k))
        return done


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
class Reporter:
    def __init__(self, model, csv_path, verbose=False, show_all=False, min_conf=0.5,
                 scan_ports=20, scan_window=10.0, quiet=False):
        self.model = model
        self.quiet = quiet
        self.lock = threading.RLock()
        self.recent_flows = deque(maxlen=40)
        self.recent_flagged = deque(maxlen=300)
        self.scan_ports = scan_ports
        self.scan_window = scan_window
        self.recent_ports = defaultdict(dict)
        self.verbose = verbose
        self.show_all = show_all
        self.min_conf = min_conf
        self.counts = Counter()
        self.groups = defaultdict(lambda: {"flows": 0, "ports": set(), "first": None, "last": None,
                                           "printed": 0, "printed_at": 0.0})
        self.dirty = set()
        self.csv_file = None
        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            self.csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(["time", "src", "sport", "dst", "dport", "proto", "packets",
                               "verdict", "predicted", "confidence", "recon_error", "is_anomaly"]
                              + model.features)

    def verdict(self, r):
        if r["predicted"] != "Normal Traffic" and r["confidence"] >= self.min_conf:
            return r["predicted"]
        if r["is_anomaly"]:
            return "Anomaly"
        return "Normal"

    def handle(self, flows):
        if not flows:
            return
        with self.lock:
            self._handle(flows)

    def _handle(self, flows):
        feats = [f.features() for f in flows]
        results = self.model.predict(feats)
        for f, x, r in zip(flows, feats, results):
            v = self.verdict(r)
            self.counts[v] += 1
            when = datetime.fromtimestamp(f.start).strftime("%H:%M:%S")

            if self.csv_file and not self.csv_file.closed:
                self.csv.writerow([when, f.src, f.sport, f.dst, f.dport, f.proto, len(f.times),
                                   v, r["predicted"], f"{r['confidence']:.4f}",
                                   f"{r['recon_error']:.5f}", int(r["is_anomaly"])]
                                  + [x[n] for n in self.model.features])

            if v != "Normal":
                g = self.groups[(v, f.src, f.dst)]
                g["flows"] += 1
                g["ports"].add(f.dport)
                g["first"] = min(g["first"] or f.start, f.start)
                g["last"] = max(g["last"] or f.last, f.last)
                self.dirty.add((v, f.src, f.dst))

            self.check_scan_rule(f)

            row = {"Time": when, "Verdict": v, "Model class": r["predicted"],
                   "Confidence": round(r["confidence"] * 100, 1),
                   "Recon. error": round(r["recon_error"], 4),
                   "Source": f"{f.src}:{f.sport}", "Destination": f"{f.dst}:{f.dport}",
                   "Proto": {6: "TCP", 17: "UDP"}.get(f.proto, str(f.proto)),
                   "Packets fwd/bwd": f"{len(f.fwd_lens)}/{len(f.bwd_lens)}"}
            self.recent_flows.appendleft(row)
            if v != "Normal":
                self.recent_flagged.appendleft(row)

            if self.quiet:
                continue
            if self.show_all or (self.verbose and v != "Normal"):
                color = GREEN if v == "Normal" else (YELLOW if v == "Anomaly" else RED)
                print(f"{DIM}{when}{RESET} {color}{v:<14}{RESET} "
                      f"{r['confidence'] * 100:5.1f}%  err {r['recon_error']:.3f}  "
                      f"{f.describe()}  pkts {len(f.fwd_lens)}/{len(f.bwd_lens)}")
        if self.csv_file and not self.csv_file.closed:
            self.csv_file.flush()

    def check_scan_rule(self, f):
        """Plain rule, separate from the model: one source touching many
        destination ports on one host within a short window."""
        if not self.scan_ports:
            return
        seen = self.recent_ports[(f.src, f.dst)]
        seen[f.dport] = f.start
        cutoff = f.start - self.scan_window
        for port in [p for p, t in seen.items() if t < cutoff]:
            del seen[port]
        if len(seen) >= self.scan_ports:
            key = (RULE_SCAN, f.src, f.dst)
            g = self.groups[key]
            g["ports"].update(seen.keys())
            g["flows"] = len(g["ports"])
            g["first"] = min(g["first"] or f.start, min(seen.values()))
            g["last"] = max(g["last"] or f.last, f.last)
            self.dirty.add(key)

    def print_alerts(self, final=False):
        if self.quiet:
            return
        now = time.time()
        for key in sorted(self.dirty):
            v, src, dst = key
            g = self.groups[key]
            if g["flows"] == g["printed"]:
                continue
            if not final and g["printed"] and now - g["printed_at"] < 5:
                continue
            g["printed"] = g["flows"]
            g["printed_at"] = now
            span = max(g["last"] - g["first"], 0)
            color = MAGENTA if v == RULE_SCAN else YELLOW if v == "Anomaly" else RED
            ports = sorted(g["ports"])
            port_txt = ", ".join(map(str, ports[:6])) + (" ..." if len(ports) > 6 else "")
            print(f"{color}ALERT {v}{RESET}  {src} -> {dst}  "
                  f"{g['flows']} flows, {len(ports)} dst ports ({port_txt}) over {span:.1f}s")
        self.dirty = {k for k in self.dirty if self.groups[k]["flows"] != self.groups[k]["printed"]}

    def alert_rows(self):
        """Grouped alerts, newest activity first, for the web dashboard."""
        with self.lock:
            rows = []
            for (v, src, dst), g in self.groups.items():
                ports = sorted(g["ports"])
                port_txt = ", ".join(map(str, ports[:6])) + (" ..." if len(ports) > 6 else "")
                rows.append({
                    "Detected by": "Rule" if v == RULE_SCAN else "Model",
                    "Alert": v, "Source": src, "Destination": dst,
                    "Flows": g["flows"], "Dst ports": len(ports), "Ports": port_txt,
                    "First seen": datetime.fromtimestamp(g["first"]).strftime("%H:%M:%S"),
                    "Last seen": datetime.fromtimestamp(g["last"]).strftime("%H:%M:%S"),
                    "_last": g["last"],
                })
            rows.sort(key=lambda r: -r["_last"])
            for r in rows:
                del r["_last"]
            return rows

    def status(self):
        total = sum(self.counts.values())
        parts = [f"{k} {v}" for k, v in self.counts.most_common()]
        return f"{total} flows classified: " + (", ".join(parts) if parts else "none yet")

    def summary(self):
        print("\n" + "-" * 70)
        print("Summary")
        print("-" * 70)
        print(self.status())
        if self.groups:
            print("\nFlagged traffic by source (RULE lines come from the port-scan rule, not the model):")
            for (v, src, dst), g in sorted(self.groups.items(), key=lambda kg: -kg[1]["flows"]):
                print(f"  {v:<14} {src:>15} -> {dst:<15} {g['flows']:>6} flows, "
                      f"{len(g['ports'])} ports")
        if self.csv_file:
            if not self.csv_file.closed:
                self.csv_file.close()
            print(f"\nEvery flow with its features was saved to {self.csv_file.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def resolve_iface(name):
    from scapy.all import conf
    if name is None:
        return conf.iface
    if name.lower() in ("loopback", "lo", "localhost"):
        lb = getattr(conf, "loopback_name", None)
        return lb or "\\Device\\NPF_Loopback"
    return name


def run_pcap(path, table, reporter):
    from scapy.all import PcapReader
    last_tick = None
    with PcapReader(path) as reader:
        for pkt in reader:
            p = parse_packet(pkt)
            if p is None:
                continue
            reporter.handle(table.add(p))
            if last_tick is None:
                last_tick = p["ts"]
            if p["ts"] - last_tick >= 1.0:
                reporter.handle(table.expire(p["ts"]))
                last_tick = p["ts"]
    reporter.handle(table.expire(0, everything=True))
    reporter.print_alerts(final=True)


class LiveMonitor:
    """Capture on one interface in the background and classify flows once a
    second. Used by the command line (run_live) and by the Gradio tab."""

    def __init__(self, model, idle_timeout=15.0, min_conf=0.5, scan_ports=20, scan_window=10.0,
                 bpf="ip and (tcp or udp)", save_csv=True, quiet=True, verbose=False, show_all=False):
        self.model = model
        self.idle_timeout = idle_timeout
        self.bpf = bpf
        self.save_csv = save_csv
        self.reporter_args = dict(verbose=verbose, show_all=show_all, min_conf=min_conf,
                                  scan_ports=scan_ports, scan_window=scan_window, quiet=quiet)
        self.reporter = None
        self.iface_name = None
        self.started_at = None
        self.error = None
        self._sniffer = None
        self._thread = None
        self._stop = threading.Event()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, iface):
        from scapy.all import AsyncSniffer
        if self.running:
            return True
        self.error = None
        csv_path = None
        if self.save_csv:
            csv_path = os.path.join(HERE, "captures", f"flows_{datetime.now():%Y%m%d_%H%M%S}.csv")
        self.table = FlowTable(self.idle_timeout)
        self.reporter = Reporter(self.model, csv_path, **self.reporter_args)
        self._pending = []
        self._pending_lock = threading.Lock()

        def on_packet(pkt):
            p = parse_packet(pkt)
            if p is None:
                return
            finished = self.table.add(p)
            if finished:
                with self._pending_lock:
                    self._pending.extend(finished)

        self._sniffer = AsyncSniffer(iface=iface, prn=on_packet, store=False, filter=self.bpf)
        try:
            self._sniffer.start()
        except Exception as e:
            self.error = f"Capture did not start: {e}"
            return False
        time.sleep(0.5)
        if not self._sniffer.running:
            self.error = ("Capture did not start. Is Npcap installed, and is the interface name right? "
                          "Try: python live_nids.py --list-ifaces")
            return False

        self.iface_name = getattr(iface, "description", None)
        if not self.iface_name:
            try:
                from scapy.all import conf
                self.iface_name = conf.ifaces.dev_from_networkname(iface).description
            except Exception:
                self.iface_name = str(iface)
        self.started_at = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _drain(self):
        with self._pending_lock:
            done = self._pending[:]
            self._pending.clear()
        return done

    def _loop(self):
        last_status = time.time()
        while not self._stop.wait(1.0):
            now = time.time()
            try:
                self.reporter.handle(self._drain() + self.table.expire(now))
            except Exception as e:
                self.error = f"Classification error: {e}"
            self.reporter.print_alerts()
            if not self.reporter.quiet and now - last_status >= 10:
                print(f"{DIM}[{datetime.now():%H:%M:%S}] {self.reporter.status()}{RESET}")
                last_status = now
        try:
            self._sniffer.stop()
        except Exception:
            pass
        self.reporter.handle(self._drain() + self.table.expire(0, everything=True))
        self.reporter.print_alerts(final=True)

    def stop(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=30)
        if self.reporter and self.reporter.csv_file and not self.reporter.csv_file.closed:
            self.reporter.csv_file.close()


def run_live(iface, model, args):
    monitor = LiveMonitor(model, args.idle_timeout, args.min_conf, args.scan_ports, args.scan_window,
                          args.filter, save_csv=not args.no_csv, quiet=False,
                          verbose=args.verbose, show_all=args.show_all)
    if not monitor.start(iface):
        print(monitor.error)
        return None
    print(f"Capturing on {monitor.iface_name}. Press Ctrl+C to stop.\n")
    try:
        while monitor.running:
            time.sleep(0.5)
            if args.duration and time.time() - monitor.started_at >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
    return monitor.reporter


def list_interfaces():
    """(label, value) pairs for capture interfaces that have an IPv4 address,
    default interface first, loopback last."""
    from scapy.all import conf
    default = conf.iface
    out = []
    for iface in conf.ifaces.values():
        ip = getattr(iface, "ip", None)
        if not ip or ip.startswith("169.254") or ip.startswith("127."):
            continue
        label = f"{iface.description} ({ip})"
        if iface.network_name == getattr(default, "network_name", None):
            out.insert(0, (label, iface.network_name))
        else:
            out.append((label, iface.network_name))
    out.append(("Loopback, 127.0.0.1 (use this for the test attacks)", resolve_iface("loopback")))
    return out


def main():
    ap = argparse.ArgumentParser(description="Live network intrusion detection with the trained NIDS model")
    ap.add_argument("--iface", help="interface to capture on (default: the one with the default route; 'loopback' for 127.0.0.1)")
    ap.add_argument("--pcap", help="read packets from a pcap file instead of capturing live")
    ap.add_argument("--list-ifaces", action="store_true", help="list capture interfaces and exit")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--idle-timeout", type=float, default=15.0, help="end a flow after this many idle seconds")
    ap.add_argument("--min-conf", type=float, default=0.5, help="minimum classifier confidence to call a flow an attack")
    ap.add_argument("--filter", default="ip and (tcp or udp)", help="BPF capture filter")
    ap.add_argument("--verbose", action="store_true", help="print every flagged flow, not only grouped alerts")
    ap.add_argument("--show-all", action="store_true", help="print every flow, including normal ones")
    ap.add_argument("--scan-ports", type=int, default=20, help="rule: alert when one source hits this many ports on one host (0 = rule off)")
    ap.add_argument("--scan-window", type=float, default=10.0, help="rule: time window in seconds for --scan-ports")
    ap.add_argument("--no-csv", action="store_true", help="don't save flows to captures/*.csv")
    args = ap.parse_args()

    if os.name == "nt":
        os.system("")

    if args.list_ifaces:
        from scapy.all import conf
        conf.ifaces.show()
        print(f"\nDefault: {conf.iface}")
        print(f"Loopback: {getattr(conf, 'loopback_name', 'n/a')}")
        return

    print("Loading model...")
    model = Model()
    print(f"Model ready: {len(model.features)} features, classes {model.classes}, "
          f"anomaly threshold {model.threshold:.4f}")

    if args.pcap:
        csv_path = None
        if not args.no_csv:
            csv_path = os.path.join(HERE, "captures", f"flows_{datetime.now():%Y%m%d_%H%M%S}.csv")
        table = FlowTable(args.idle_timeout)
        reporter = Reporter(model, csv_path, args.verbose, args.show_all, args.min_conf,
                            args.scan_ports, args.scan_window)
        run_pcap(args.pcap, table, reporter)
    else:
        reporter = run_live(resolve_iface(args.iface), model, args)

    if reporter:
        reporter.summary()


if __name__ == "__main__":
    main()
