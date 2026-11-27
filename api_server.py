"""
Small local HTTP API (standard library only, no extra install).

    python api_server.py --port 8000

    curl -X POST localhost:8000/detect    -d '{"text": "Bonjour", "assurance": "high"}'
    curl -X POST localhost:8000/analyze   -d '{"text": "Kal meeting 5 baje hai"}'
    curl -X POST localhost:8000/translate -d '{"text": "Ou est la gare ?", "target": "English"}'
    curl localhost:8000/health
Every answer carries 'reliable' so an application can show "not sure" instead of a firm answer.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from linguascope import analyze_text, detect_language, translate_text


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def handle(path, payload):
    text = (payload or {}).get("text", "")
    if not isinstance(text, str) or not text.strip():
        return 400, {"error": "'text' must be a non-empty string"}
    assurance = payload.get("assurance", "standard")
    try:
        if path == "/detect":
            return 200, _clean(detect_language(text, assurance))
        if path == "/analyze":
            r = analyze_text(text, assurance)
            r["code_mixed"]["tokens"] = [(t, l) for t, l in r["code_mixed"]["tokens"]]
            return 200, _clean(r)
        if path == "/translate":
            return 200, _clean(translate_text(text, source=payload.get("source"),
                                              target=payload.get("target", "English")))
    except ValueError as exc:
        return 400, {"error": str(exc)}
    return 404, {"error": "unknown endpoint"}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(*((200, {"status": "ok"}) if self.path == "/health" else (404, {"error": "unknown endpoint"})))

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._send(400, {"error": "body must be JSON"})
        self._send(*handle(self.path, payload))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"LinguaScope API on http://{a.host}:{a.port}  (Ctrl+C to stop)")
    HTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
