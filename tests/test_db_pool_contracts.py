from unittest.mock import Mock

from app.core import db


def test_pool_opens_lazily_and_reuses_open_pool(monkeypatch):
    instance = Mock(closed=False)
    factory = Mock(return_value=instance)
    monkeypatch.setattr(db, "_db_pool", None)
    monkeypatch.setattr(db, "ConnectionPool", factory)

    assert db.pool() is instance
    assert db.pool() is instance
    factory.assert_called_once()
    instance.open.assert_called_once_with()


def test_pool_replaces_closed_pool(monkeypatch):
    old = Mock(closed=True)
    new = Mock(closed=False)
    factory = Mock(return_value=new)
    monkeypatch.setattr(db, "_db_pool", old)
    monkeypatch.setattr(db, "ConnectionPool", factory)

    assert db.pool() is new
    new.open.assert_called_once_with()
