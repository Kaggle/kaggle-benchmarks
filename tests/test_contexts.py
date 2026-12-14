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

import dataclasses
import threading

from kaggle_benchmarks import chats, contexts


def test_enter():
    main = contexts.get_current()

    with contexts.enter(chat=chats.Chat(name="sub")) as ctx:
        assert contexts.get_current() is ctx
        assert "sub" == ctx.chat.name
        assert main is ctx.parent

    assert contexts.get_current() is not ctx


def test_use_restores_previous_context():
    main = contexts.get_current()
    token = contexts.CancellationToken()
    scoped = dataclasses.replace(main, cancellation_token=token)

    with contexts.use(scoped):
        assert contexts.get_current() is scoped
        assert contexts.get_current().cancellation_token is token

    assert contexts.get_current() is main


def test_cancellation_token_chains_and_serializes_with_cancel():
    parent = contexts.CancellationToken()
    child = contexts.CancellationToken(parent=parent)

    assert not parent.cancelled
    assert not child.cancelled

    in_hold = threading.Event()
    release_hold = threading.Event()
    cancel_done = threading.Event()

    def hold_worker():
        with child.hold_if_active() as active:
            assert active
            in_hold.set()
            assert release_hold.wait(timeout=5.0)

    def cancel_worker():
        parent.cancel()
        cancel_done.set()

    holder = threading.Thread(target=hold_worker)
    holder.start()
    assert in_hold.wait(timeout=5.0)

    canceller = threading.Thread(target=cancel_worker)
    canceller.start()
    # cancel() must wait until hold_if_active exits.
    assert not cancel_done.wait(timeout=0.05)

    release_hold.set()
    holder.join(timeout=5.0)
    canceller.join(timeout=5.0)

    assert cancel_done.is_set()
    assert parent.cancelled
    assert child.cancelled
    with child.hold_if_active() as active:
        assert not active
