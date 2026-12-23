"""Terminal progress with immediate stage updates and a heartbeat during long operations."""

import sys
import threading
import time


class Progress:
    def __init__(self, label, interval=10, immediate=True):
        self.label = label
        self.interval = interval
        self.immediate = immediate
        self.message = "starting"
        self.started = time.monotonic()
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def __enter__(self):
        self._print()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stopped.set()
        self.thread.join()
        with self.lock:
            self.message = "finished" if exc_type is None else "stopped due to an error"
        self._print()

    def update(self, message):
        should_print = False
        with self.lock:
            if message != self.message:
                self.message = message
                should_print = self.immediate and not self.stopped.is_set()
        if should_print:
            self._print()

    def _print(self):
        with self.lock:
            elapsed = time.monotonic() - self.started
            stamp = f"{elapsed:.1f}s" if 0 < elapsed < 10 else f"{elapsed:.0f}s"
            print(f"[{self.label} {stamp}] {self.message}", file=sys.stderr, flush=True)

    def _heartbeat(self):
        while not self.stopped.wait(self.interval):
            self._print()
