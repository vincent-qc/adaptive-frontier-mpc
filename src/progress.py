from multiprocessing.managers import BaseManager
from threading import Lock


class Progress:
    def __init__(self, total):
        self.total = total
        self.current = 0
        self.lock = Lock()

    def add(self, steps):
        with self.lock:
            self.current += steps

    def get_progress(self):
        with self.lock:
            return {"current": self.current, "total": self.total}


class ProgressManager(BaseManager):
    pass


ProgressManager.register("Progress", Progress)
