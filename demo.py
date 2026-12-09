"""CPU fixture for the real HTTP, scoring, and adaptive selection loop."""
import json
import sys
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions":
            state = json.loads(body["messages"][-1]["content"])
            self.send_agent_choice(state)
            return
        if self.path != "/v1/completions":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        initial_delay = {
            "baseline": 0.24, "other": 0.21, "tuned": 0.09,
            "decode-heavy": 0.08, "balanced": 0.015, "prefill-heavy": 0.21,
        }[self.server.profile]
        time.sleep(initial_delay)
        self.send_event({"choices": [{"text": "first", "finish_reason": None}]})
        time.sleep(0.02)
        self.send_event({"choices": [{"text": "remaining", "finish_reason": "length"}]})
        self.send_event({"choices": [], "usage": {
            "prompt_tokens": 30, "completion_tokens": body["max_tokens"],
        }})
        self.wfile.write(b"data: [DONE]\n\n")

    def send_event(self, data):
        self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
        self.wfile.flush()

    def send_agent_choice(self, state):
        history = state["history"]
        previous = history[-1]
        if len(history) == 2:
            target = "/aggregated/chunk512"
            reason = "Start by changing the prefill chunk size in the aggregated baseline."
        elif "/aggregated/" in previous["candidate_id"] or not previous.get("metrics", {}).get("eligible"):
            target = "/1P3D/default"
            reason = "Compare the last operating point with a decode-heavy split."
        else:
            target = "/2P2D/default"
            reason = "A split passed the SLO. Try a more balanced allocation on the same budget."
        candidate = next(
            (row for row in state["remaining"] if row["id"].endswith(target)),
            state["remaining"][0],
        )
        message = json.dumps({"candidate_id": candidate["id"], "reason": reason})
        body = json.dumps({"choices": [{"message": {"content": message}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def demo_agent():
    with ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", "demo-policy", None
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), DemoHandler) as server:
        server.profile = sys.argv[3]
        server.serve_forever()
