"""
Safe test attacks for live_nids.py. Everything targets 127.0.0.1 only, so no
packet leaves the laptop. Run live_nids.py --iface loopback in one terminal and
one of these in another.

  python test_attack.py scan         TCP connect scan of ports 1-1024
  python test_attack.py bruteforce   many failed FTP logins against a fake FTP server on port 21
  python test_attack.py flood        burst of HTTP requests against a local web server on port 80
  python test_attack.py webattack    SQL injection / XSS style requests against the same web server

The servers are started by this script and stop when it ends. They only
listen on 127.0.0.1.
"""

import argparse
import socket
import socketserver
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

TARGET = "127.0.0.1"


# ---------------------------------------------------------------------------
# Fake servers
# ---------------------------------------------------------------------------
class FakeFTPHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"220 Test FTP server ready\r\n")
        for _ in range(10):
            line = self.rfile.readline()
            if not line:
                return
            cmd = line.decode(errors="ignore").strip().upper()
            if cmd.startswith("USER"):
                self.wfile.write(b"331 Password required\r\n")
            elif cmd.startswith("PASS"):
                time.sleep(0.01)
                self.wfile.write(b"530 Login incorrect\r\n")
            elif cmd.startswith("QUIT"):
                self.wfile.write(b"221 Bye\r\n")
                return
            else:
                self.wfile.write(b"500 Unknown command\r\n")


class QuietHTTPHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"<html><body>test page</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self.do_GET()

    def log_message(self, *args):
        pass


def start_server(server):
    server.daemon_threads = True
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


def start_ftp(port):
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    return start_server(socketserver.ThreadingTCPServer((TARGET, port), FakeFTPHandler))


def start_http(port):
    return start_server(ThreadingHTTPServer((TARGET, port), QuietHTTPHandler))


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------
def port_scan(first, last, workers):
    def probe(port):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        try:
            return port if s.connect_ex((TARGET, port)) == 0 else None
        finally:
            s.close()

    print(f"Connect scan of {TARGET} ports {first}-{last} ...")
    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        open_ports = [p for p in pool.map(probe, range(first, last + 1)) if p]
    print(f"Done in {time.time() - started:.1f}s. Open ports: {open_ports or 'none'}")


def brute_force(port, attempts):
    start_ftp(port)
    time.sleep(0.3)
    passwords = ["123456", "password", "admin", "letmein", "qwerty", "root", "toor", "12345678"]
    print(f"Trying {attempts} FTP logins against {TARGET}:{port} ...")
    started = time.time()
    for i in range(attempts):
        try:
            with socket.create_connection((TARGET, port), timeout=2) as s:
                f = s.makefile("rwb")
                f.readline()
                f.write(b"USER admin\r\n"); f.flush(); f.readline()
                pw = passwords[i % len(passwords)] + str(i)
                f.write(f"PASS {pw}\r\n".encode()); f.flush(); f.readline()
                f.write(b"QUIT\r\n"); f.flush(); f.readline()
        except OSError as e:
            print(f"attempt {i}: {e}")
    print(f"Done in {time.time() - started:.1f}s.")


def http_request(port, path="/", method="GET", body=b""):
    try:
        with socket.create_connection((TARGET, port), timeout=2) as s:
            req = (f"{method} {path} HTTP/1.1\r\nHost: {TARGET}\r\n"
                   f"User-Agent: test-attack\r\nContent-Length: {len(body)}\r\n"
                   f"Connection: close\r\n\r\n").encode() + body
            s.sendall(req)
            while s.recv(4096):
                pass
    except OSError:
        pass


def flood(port, seconds, workers):
    start_http(port)
    time.sleep(0.3)
    print(f"Sending HTTP requests to {TARGET}:{port} for {seconds:.0f}s with {workers} threads ...")
    stop = time.time() + seconds
    count = [0]
    lock = threading.Lock()

    def worker():
        while time.time() < stop:
            http_request(port)
            with lock:
                count[0] += 1

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Sent {count[0]} requests.")


def web_attack(port, rounds):
    start_http(port)
    time.sleep(0.3)
    payloads = [
        "' OR '1'='1", "1; DROP TABLE users--", "admin'--", "' UNION SELECT username, password FROM users--",
        "<script>alert(1)</script>", "<img src=x onerror=alert(document.cookie)>",
    ]
    print(f"Sending {rounds} injection-style requests to {TARGET}:{port} ...")
    for i in range(rounds):
        p = payloads[i % len(payloads)]
        if i % 2:
            http_request(port, f"/login.php?user={quote(p)}&pass=x")
        else:
            http_request(port, "/login.php", "POST", f"username={quote(p)}&password=x&Login=Login".encode())
        time.sleep(0.05)
    print("Done.")


def main():
    ap = argparse.ArgumentParser(description="Safe local test attacks (127.0.0.1 only)")
    sub = ap.add_subparsers(dest="attack", required=True)

    s = sub.add_parser("scan", help="TCP connect scan")
    s.add_argument("--first", type=int, default=1)
    s.add_argument("--last", type=int, default=1024)
    s.add_argument("--workers", type=int, default=200)

    b = sub.add_parser("bruteforce", help="failed FTP logins")
    b.add_argument("--port", type=int, default=21)
    b.add_argument("--attempts", type=int, default=300)

    f = sub.add_parser("flood", help="HTTP request flood")
    f.add_argument("--port", type=int, default=80)
    f.add_argument("--seconds", type=float, default=10)
    f.add_argument("--workers", type=int, default=20)

    w = sub.add_parser("webattack", help="SQL injection / XSS style requests")
    w.add_argument("--port", type=int, default=80)
    w.add_argument("--rounds", type=int, default=200)

    args = ap.parse_args()
    if args.attack == "scan":
        port_scan(args.first, args.last, args.workers)
    elif args.attack == "bruteforce":
        brute_force(args.port, args.attempts)
    elif args.attack == "flood":
        flood(args.port, args.seconds, args.workers)
    elif args.attack == "webattack":
        web_attack(args.port, args.rounds)


if __name__ == "__main__":
    main()
