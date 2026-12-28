"""Local newline-delimited JSON transport. Never retry a possibly committed write."""

import json
import os
from pathlib import Path
import subprocess
from threading import Lock
from queue import Queue, Empty

from hermes_sdk.memory import spawn_context_thread

EXE = (
    Path(__file__).resolve().parent
    / "engine"
    / ("EllieBridge.exe" if os.name == "nt" else "EllieBridge")
)


def read_responses(stream, replies):
    try:
        with stream:
            for line in stream:
                replies.put(line)
    finally:
        replies.put(None)


class Engine:
    def __init__(self, home):
        self.directory = Path(home).resolve() / "plugin-data" / "ellie"
        self.process = None
        self.lock = Lock()

    def _start(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        # No provider credentials, dotnet startup hooks or model path overrides.
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in {
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "LOCALAPPDATA",
                "USERPROFILE",
                "HOME",
                "LANG",
                "TZ",
            }
        }
        self.process = subprocess.Popen(
            [str(EXE), str(self.directory)],
            cwd=EXE.parent,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            stderr=subprocess.DEVNULL,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.replies = Queue()
        spawn_context_thread(
            read_responses, args=(self.process.stdout, self.replies), name="ellie-pipe"
        ).start()

    def call(self, op, **fields):
        with self.lock:
            if self.process is None:
                self._start()
            try:
                self.process.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
                self.process.stdin.flush()
                line = self.replies.get(timeout=7 if op == "prefetch" else 20)
                if not line:
                    raise EOFError()
                result = json.loads(line)
            except (OSError, Empty, EOFError, ValueError):
                self._close()
                raise RuntimeError("Ellie engine communication failed") from None
            if isinstance(result, dict) and "error" in result:
                raise RuntimeError("Ellie engine failed: " + result["error"])
            return result

    def _close(self):
        process, self.process = self.process, None
        if process:
            try:
                process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self):
        with self.lock:
            self._close()
