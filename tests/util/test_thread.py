"""Test Home Assistant thread utils."""

import asyncio
from threading import Event
from unittest.mock import Mock, patch

import pytest

from homeassistant.core import HomeAssistant
from homeassistant.util import thread
from homeassistant.util.async_ import run_callback_threadsafe
from homeassistant.util.thread import ThreadWithException


async def test_thread_with_exception_invalid(hass: HomeAssistant) -> None:
    """Test throwing an invalid thread exception."""

    finish_event = asyncio.Event()

    def _do_nothing(*_):
        run_callback_threadsafe(hass.loop, finish_event.set)

    test_thread = ThreadWithException(target=_do_nothing)
    test_thread.start()
    await asyncio.wait_for(finish_event.wait(), timeout=0.1)

    with pytest.raises(TypeError):
        test_thread.raise_exc(_EmptyClass())
    test_thread.join()


async def test_thread_not_started(hass: HomeAssistant) -> None:
    """Test throwing when the thread is not started."""

    test_thread = ThreadWithException(target=lambda *_: None)

    with pytest.raises(AssertionError):
        test_thread.raise_exc(TimeoutError)


async def test_thread_fails_raise() -> None:
    """Test throwing after already ended."""

    test_thread = ThreadWithException(target=lambda *_: None)
    test_thread.start()
    test_thread.join()

    # After the thread has ended, its id may still briefly resolve to a live
    # thread state, so patch it to an id guaranteed not to exist to
    # deterministically exercise the "Thread not found" path.
    with (
        patch.object(test_thread, "_ident", -1),
        pytest.raises(ValueError, match="Thread not found"),
    ):
        test_thread.raise_exc(ValueError)


class _EmptyClass:
    """An empty class."""


async def test_deadlock_safe_shutdown_no_threads() -> None:
    """Test we can shutdown without deadlock without any threads to join."""

    dead_thread_mock = Mock(
        join=Mock(), daemon=False, is_alive=Mock(return_value=False)
    )
    daemon_thread_mock = Mock(
        join=Mock(), daemon=True, is_alive=Mock(return_value=True)
    )
    mock_threads = [
        dead_thread_mock,
        daemon_thread_mock,
    ]

    with patch("homeassistant.util.threading.enumerate", return_value=mock_threads):
        thread.deadlock_safe_shutdown()

    assert not dead_thread_mock.join.called
    assert not daemon_thread_mock.join.called


async def test_deadlock_safe_shutdown() -> None:
    """Test we can shutdown without deadlock."""

    normal_thread_mock = Mock(
        join=Mock(), daemon=False, is_alive=Mock(return_value=True)
    )
    dead_thread_mock = Mock(
        join=Mock(), daemon=False, is_alive=Mock(return_value=False)
    )
    daemon_thread_mock = Mock(
        join=Mock(), daemon=True, is_alive=Mock(return_value=True)
    )
    exception_thread_mock = Mock(
        join=Mock(side_effect=Exception), daemon=False, is_alive=Mock(return_value=True)
    )
    mock_threads = [
        normal_thread_mock,
        dead_thread_mock,
        daemon_thread_mock,
        exception_thread_mock,
    ]

    with patch("homeassistant.util.threading.enumerate", return_value=mock_threads):
        thread.deadlock_safe_shutdown()

    expected_timeout = thread.THREADING_SHUTDOWN_TIMEOUT / 2

    assert normal_thread_mock.join.call_args[0] == (expected_timeout,)
    assert not dead_thread_mock.join.called
    assert not daemon_thread_mock.join.called
    assert exception_thread_mock.join.call_args[0] == (expected_timeout,)


async def test_deadlock_safe_shutdown_calls_threading_atexits() -> None:
    """Test that shutdown calls the threading atexit hooks in reverse order."""
    called: list[int] = []
    done = Event()

    def _first() -> None:
        called.append(1)

    def _second() -> None:
        called.append(2)
        done.set()

    with (
        patch.object(thread.threading, "_threading_atexits", [_first, _second]),
        patch("homeassistant.util.threading.enumerate", return_value=[]),
    ):
        thread.deadlock_safe_shutdown()

    assert done.wait(1)
    assert called == [2, 1]


async def test_deadlock_safe_shutdown_survives_atexit_error() -> None:
    """Test that a failing threading atexit hook does not break shutdown."""
    called = Event()

    def _hook() -> None:
        called.set()
        raise RuntimeError("boom")

    with (
        patch.object(thread.threading, "_threading_atexits", [_hook]),
        patch("homeassistant.util.threading.enumerate", return_value=[]),
    ):
        thread.deadlock_safe_shutdown()

    assert called.is_set()
