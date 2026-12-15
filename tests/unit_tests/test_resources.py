"""Focused lease checks. Committed unexecuted (user requested no goose test run).

Covers: same-thread reentrancy, different-thread exclusion, cross-process
exclusion and release after ``BaseException``.
"""
import multiprocessing as mp
import threading

import pytest

from viki.resources import gpu_lease


def test_nested_same_thread_is_reentrant(tmp_path):
    lease = gpu_lease(tmp_path)
    with lease.acquire():
        with lease.acquire():
            pass
    # Fully released after the nested exits.
    with lease.acquire():
        pass


def test_different_thread_is_excluded(tmp_path):
    lease = gpu_lease(tmp_path)
    held = threading.Event()
    release = threading.Event()

    def holder():
        with lease.acquire():
            held.set()
            release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        with pytest.raises(RuntimeError, match="another scene GPU task"):
            with lease.acquire():
                pass
    finally:
        release.set()
        thread.join()


def _hold_in_child(directory, ready, hold):
    lease = gpu_lease(directory)
    with lease.acquire():
        ready.set()
        hold.wait(10)


def test_cross_process_is_excluded(tmp_path):
    ready, hold = mp.Event(), mp.Event()
    child = mp.Process(target=_hold_in_child, args=(str(tmp_path), ready, hold))
    child.start()
    try:
        assert ready.wait(10)
        with pytest.raises(RuntimeError, match="another scene GPU task"):
            with gpu_lease(tmp_path).acquire():
                pass
    finally:
        hold.set()
        child.join(10)


def test_release_on_base_exception(tmp_path):
    lease = gpu_lease(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        with lease.acquire():
            raise KeyboardInterrupt
    with lease.acquire():
        pass
