"""One interruptible full-grid worker per viewer. The latest contact wins."""

import tempfile
import threading

from PySide6 import QtCore as C


class FullWorker(C.QThread):
    status = C.Signal(int, str)
    result = C.Signal(int, object)
    failure = C.Signal(int, str)

    def __init__(self, parent):
        super().__init__(parent)
        self.cv = threading.Condition()
        self.pending = None
        self.generation = 0

    def submit(self, request=None):
        with self.cv:
            self.generation += 1
            self.pending = request
            self.cv.notify()
            return self.generation

    def shutdown(self):
        self.requestInterruption()
        self.submit()
        self.wait()

    def run(self):
        model = None
        scratch = None
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(
                        lambda: (
                            self.isInterruptionRequested() or self.pending is not None
                        )
                    )
                    if self.isInterruptionRequested():
                        return
                    serial = self.generation
                    geo, point, layer, radius, direction = self.pending
                    self.pending = None
                latest = ""

                def progress(message, serial=serial):
                    nonlocal latest
                    if serial != self.generation or self.isInterruptionRequested():
                        raise InterruptedError()
                    if message != latest:
                        latest = message
                        self.status.emit(serial, message)

                try:
                    from fineclick import ClickModel

                    if model is None or model.geo != geo:
                        model = None
                        if scratch:
                            scratch.cleanup()
                        scratch = tempfile.TemporaryDirectory(prefix="LayerFEA-click-")
                        model = ClickModel(geo, scratch.name, progress)
                    report, data = model.solve(
                        point, layer, radius, direction, progress
                    )
                    if serial == self.generation:
                        self.result.emit(serial, (model.where, report, data))
                    del data
                except InterruptedError:
                    continue
                except Exception as exc:  # noqa: BLE001 - send backend errors to the viewer, keep worker usable
                    self.failure.emit(serial, str(exc) or type(exc).__name__)
        finally:
            if scratch:
                scratch.cleanup()
