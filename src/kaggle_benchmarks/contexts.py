# Copyright 2025 Kaggle Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provides context management for stateful interactions.

This module provides context management for internal framework use, not for
end-users defining benchmarks. It tracks the current chat, task, run,
and client.

The context can be viewed as the current state of a state machine, facilitating
management of complex interactions and state transitions.

A "global" context simplifies usage by avoiding explicit context passing to
functions and client code. This enables convenient shortcuts like `send(message)`,
which operates within the current conversation.

Example:

with context.enter(chat=chats.Chat()) as ctx:
    # Messages sent with 'chats.send' are scoped to this context.
    ...

"""

import contextlib
import dataclasses
import threading
from contextvars import ContextVar
from typing import Iterator, Self

from kaggle_benchmarks import chats, events, runs, utils
from kaggle_benchmarks.tasks import NonRecoverableError


class CancellationToken:
    """Thread-safe cancellation marker shared across an evaluation attempt.

    Worker threads hold the token lock(s) while finalizing and persisting a run,
    and the evaluation thread acquires the lock when cancelling on exit/timeout.
    This guarantees no abandoned straggler thread can persist late artifacts
    after an evaluation gives up.
    """

    def __init__(self, parent: Self | None = None) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._parent = parent

    @property
    def cancelled(self) -> bool:
        with self._lock:
            if self._cancelled:
                return True
        return self._parent.cancelled if self._parent is not None else False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True

    @contextlib.contextmanager
    def hold_if_active(self) -> Iterator[bool]:
        """Acquire locks root-to-leaf and yield whether this token chain is still active."""
        chain: list[CancellationToken] = []
        node: CancellationToken | None = self
        while node is not None:
            chain.append(node)
            node = node._parent
        chain.reverse()
        with contextlib.ExitStack() as stack:
            for token in chain:
                stack.enter_context(token._lock)
            yield not any(token._cancelled for token in chain)


@dataclasses.dataclass(frozen=True)
class Context:
    chat: chats.Chat = dataclasses.field(default_factory=chats.Chat)
    run: runs.Run | None = None
    parent: Self | None = None
    cancellation_token: CancellationToken | None = None


_global = Context(chat=chats.GoldfishChat())
_current: ContextVar[Context] = ContextVar("current", default=_global)


@contextlib.contextmanager
def enter(**kwargs) -> Iterator[Context]:
    """Creates a new context based on the current context, overriding the
    specified keyword arguments.
    """
    # Thread-safe: Each thread/coroutine works with a copy of the context.
    from kaggle_benchmarks._config import config

    parent = _current.get()
    new = dataclasses.replace(parent, **kwargs, parent=parent)
    token = _current.set(new)
    try:
        for key, value in kwargs.items():
            events.manager.dispatch(f"new_{key}", value)
            value.status = utils.Status.RUNNING

        status = utils.Status.SUCCESS
        yield new

    except (NonRecoverableError, KeyboardInterrupt):
        raise
    except Exception:
        status = utils.Status.FAILED
        # Re-raise it if we are within a run so the exception can be propagated.
        if parent and parent.run:
            raise
        # At root run, optionally re-raise based on config.
        elif not config.continue_with_exceptions:
            raise

    finally:
        for key, value in kwargs.items():
            value.status = status
            events.manager.dispatch(f"end_{key}", value)

        _current.reset(token)


def set(**kwargs):
    """Creates a new context based on the current context, overriding the
    specified keyword arguments. This does not create a new scope like `enter`,
    but rather changes the current context in-place.
    """
    parent = _current.get()
    new = dataclasses.replace(parent, **kwargs, parent=parent)
    _current.set(new)


def get_current() -> Context:
    """Retrieves the current context."""
    return _current.get()


def set_from_context(context: Context):
    """
    Sets the current thread's context from a provided Context object.
    This is used to propagate context to worker threads.
    """
    _current.set(context)


@contextlib.contextmanager
def use(context: Context) -> Iterator[Context]:
    """Temporarily sets the current context, restoring the previous one on exit."""
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)
