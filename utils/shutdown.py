import signal
import threading


class ShutdownInterrupted(Exception):
    def __init__(self, signal_number: int | None):
        super().__init__("Execution interrupted")
        self.exit_code = 128 + (signal_number or int(signal.SIGINT))


class ShutdownCoordinator:
    def __init__(self):
        self.requested = False
        self.signal_number: int | None = None
        self._previous = {}

    def request(self, signal_number: int | None = None) -> None:
        if not self.requested:
            self.signal_number = signal_number
            self.requested = True

    def _handle_signal(self, signal_number, _frame):
        self.request(signal_number)

    def __enter__(self):
        if threading.current_thread() is not threading.main_thread():
            return self
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                self._previous[signum] = signal.getsignal(signum)
                signal.signal(signum, self._handle_signal)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()

    def raise_if_requested(self) -> None:
        if self.requested:
            raise ShutdownInterrupted(self.signal_number)
