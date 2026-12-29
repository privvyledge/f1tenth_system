"""
Tests of the gamepad guard with a simulated gamepad and a simulated clock.

Raw reports go through a socket. The clock moves only when the guard waits, so a busy computer
cannot change a result.
"""

import os
import select
import socket
from types import SimpleNamespace

from f1tenth_stack import gamepad_guard as gg
import pytest
import rclpy
from std_msgs.msg import Float64

L1 = 0x01


class Pad:
    """A simulated gamepad: every report carries the next counter value, as the real one does."""

    def __init__(self):
        self.count = 0
        self.mine, self.theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.theirs.setblocking(False)

    def report(self, shoulder=0, face=0, ps=0):
        self.count = (self.count + 1) % 64
        return bytes([1, 128, 128, 128, 128, 8 | face << 4, shoulder, self.count << 2 | ps, 0, 0])

    def send(self, data):
        self.mine.send(data)

    def unplug(self):
        self.mine.close()


class Clock:
    """Stand in for the guard's time and select modules."""

    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def select(self, read, write, error, timeout):
        ready = select.select(read, write, error, 0)
        if not ready[0]:
            self.now += timeout
        return ready


@pytest.fixture
def rig(monkeypatch):
    """Yield (guard, plug, run): run() steps the guard while a heartbeat arrives at every step."""
    clock = Clock()
    monkeypatch.setattr(gg, 'time', clock)
    monkeypatch.setattr(gg, 'select', SimpleNamespace(select=clock.select))
    rclpy.init()
    node = gg.GamepadGuard()
    passed, zeros, plugged = [], [], []
    monkeypatch.setattr(node.heartbeat_pub, 'publish', lambda m: passed.append(clock.now))
    monkeypatch.setattr(node.stop_pub, 'publish', lambda m: zeros.append(m.drive.speed))
    monkeypatch.setattr(
        gg, 'find_pad',
        lambda: (os.dup(plugged[-1].theirs.fileno()), None) if plugged else (None, 'none'))

    def plug():
        plugged[:] = [Pad()]
        return plugged[0]

    def run(seconds, feed=None):
        """Return (heartbeats passed on, zero commands sent, seconds until the last pass)."""
        passed.clear()
        zeros.clear()
        start = clock.now
        while clock.now - start < seconds:
            if feed:
                feed()
            node.step()
            node.on_heartbeat(Float64())
            clock.sleep(0.002)
        assert all(z == 0.0 for z in zeros)
        return len(passed), len(zeros), (passed[-1] - start if passed else 0.0)

    yield node, plug, run, plugged
    if node.fd is not None:
        os.close(node.fd)
    node.destroy_node()
    rclpy.shutdown()


def opened(plug, run):
    pad = plug()
    run(0.1, lambda: pad.send(pad.report()))
    passed, zeros, _ = run(0.3, lambda: pad.send(pad.report()))
    assert passed > 10 and zeros == 0
    return pad


def test_passes_on_while_reports_arrive(rig):
    _, plug, run, _ = rig
    pad = opened(plug, run)
    passed, zeros, _ = run(0.6, lambda: pad.send(pad.report(shoulder=L1)))
    assert passed > 20 and zeros == 0


@pytest.mark.parametrize('held', [{'shoulder': L1}, {'shoulder': 2}, {'face': 1}, {'ps': 1}])
def test_stays_shut_if_a_button_is_down_at_start(rig, held):
    _, plug, run, _ = rig
    pad = plug()
    passed, zeros, _ = run(0.5, lambda: pad.send(pad.report(**held)))
    assert passed == 0 and zeros > 10


@pytest.mark.parametrize('how', ['silent', 'repeats the last report'])
def test_stall_cuts_and_needs_a_release(rig, how):
    _, plug, run, _ = rig
    pad = opened(plug, run)
    held = pad.report(shoulder=L1)
    pad.send(held)
    _, zeros, last = run(0.6, None if how == 'silent' else lambda: pad.send(held))
    assert 0.15 < last < 0.35 and zeros > 5
    passed, zeros, _ = run(0.4, lambda: pad.send(pad.report(shoulder=L1)))
    assert passed == 0 and zeros > 10
    run(0.1, lambda: pad.send(pad.report()))
    passed, zeros, _ = run(0.3, lambda: pad.send(pad.report(shoulder=L1)))
    assert passed > 10 and zeros == 0


def test_short_gap_does_not_cut(rig):
    _, plug, run, _ = rig
    pad = opened(plug, run)
    for _ in range(3):
        _, zeros, _ = run(0.1)
        assert zeros == 0
        run(0.05, lambda: pad.send(pad.report()))


def test_slow_steps_do_not_delay_the_cut_past_the_limit(rig):
    _, plug, run, _ = rig
    opened(plug, run)
    _, zeros, last = run(1.5, lambda: gg.time.sleep(0.1))
    assert last < gg.LIMIT + 0.15 and zeros > 5


def test_a_freeze_of_the_computer_does_not_cut_a_healthy_link(rig):
    _, plug, run, _ = rig
    pad = opened(plug, run)
    for _ in range(3):
        gg.time.sleep(1.0)
        for _ in range(20):
            pad.send(pad.report(shoulder=L1))
        passed, zeros, _ = run(0.1, lambda: pad.send(pad.report(shoulder=L1)))
        assert passed > 5 and zeros == 0


def test_disconnect_and_reconnect(rig):
    _, plug, run, plugged = rig
    pad = opened(plug, run)
    plugged.clear()
    pad.unplug()
    _, zeros, last = run(0.6)
    assert last < 0.35 and zeros > 5
    opened(plug, run)


def test_unknown_report_format_stays_shut(rig):
    _, plug, run, _ = rig
    pad = plug()
    passed, zeros, _ = run(0.4, lambda: pad.send(pad.report() + bytes(54)))
    assert passed == 0 and zeros > 10


def test_no_gamepad_stays_shut(rig):
    _, _, run, _ = rig
    passed, zeros, _ = run(0.4)
    assert passed == 0 and zeros > 10


@pytest.mark.parametrize('vendors, found', [
    (['046D'], 0), (['054C', '054C'], 2), (['046D', '054C'], 1)])
def test_find_pad_wants_exactly_one_sony_gamepad(tmp_path, monkeypatch, vendors, found):
    for i, vendor in enumerate(vendors):
        (tmp_path / ('nosuch%d' % i) / 'device').mkdir(parents=True)
        (tmp_path / ('nosuch%d' % i) / 'device' / 'uevent').write_text(
            'HID_ID=0005:0000%s:00000CE6\n' % vendor)
    monkeypatch.setattr(gg, 'HIDRAW', str(tmp_path / '*'))
    fd, reason = gg.find_pad()
    assert fd is None
    assert ('cannot open /dev/nosuch1' if found == 1 else 'found %d Sony' % found) in reason
