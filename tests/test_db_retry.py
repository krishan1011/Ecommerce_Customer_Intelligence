from sqlalchemy.exc import OperationalError

from src.db import retry_database_operation


class _FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self):
        return "connected"


class _FakeEngine:
    def __init__(self):
        self.attempts = 0

    def connect(self):
        self.attempts += 1
        if self.attempts < 3:
            raise OperationalError("SELECT 1", {}, RuntimeError("connection closed"))
        return _FakeConnection()


def test_database_retry_reconnects_after_two_operational_errors():
    engine = _FakeEngine()
    delays = []

    def connect_once():
        with engine.connect() as connection:
            return connection.execute()

    result = retry_database_operation(connect_once, sleep=delays.append)

    assert result == "connected"
    assert engine.attempts == 3
    assert delays == [1, 2]
