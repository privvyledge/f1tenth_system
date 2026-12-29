"""
Pass the command gate's heartbeat on only while the gamepad is really sending.

A stalled Bluetooth link stays "connected", and joy_node's autorepeat keeps re-sending the last
held state, so a heartbeat made from `joy` cannot see the stall. The gamepad's raw HID reports
can: they arrive at several hundred per second even when nobody touches it, and each carries a
counter, so a report equal to the one before is old data and does not count.

In:  command_gate/heartbeat (from joy_teleop).
Out: command_gate/heartbeat_checked (what the command gate has to listen to).

While the heartbeat is cut, zero speed is also published on `estop`, the mux's highest priority.
The gate alone only stops commands, and the VESC would then hold its last speed until its own
timeout. After a stall the guard stays shut until reports are back and every shoulder and face
button was seen released. If this node dies the gate gets no heartbeat and closes.

Works with one DualSense on Bluetooth; other Sony gamepads are untested. Anything else keeps the
car still. For tests on the car, SIGUSR1 pretends the gamepad is silent for 5 s and SIGUSR2 that it
repeats its last report for 5 s; both can only stop the car.
"""

import glob
import os
import select
import signal
import time

from ackermann_msgs.msg import AckermannDriveStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64

STALL = 0.20      # s without a new raw report; the longest gap on a healthy link was 0.008 s
TICK = 0.02       # s; one step never counts for more, so our own delays are not read as silence
LIMIT = 0.50      # s of real time without a new raw report always cuts, however slow the steps
REMIND = 30.0     # s between repeated log lines
VENDOR = '054C'   # Sony
HIDRAW = '/sys/class/hidraw/*'


def find_pad():
    """Open the raw device of the only Sony gamepad. Return (fd, None) or (None, reason)."""
    pads = []
    for path in glob.glob(HIDRAW):
        try:
            with open(path + '/device/uevent') as f:
                if ':0000' + VENDOR + ':' in f.read().upper():
                    pads.append('/dev/' + os.path.basename(path))
        except OSError:
            pass
    if len(pads) != 1:
        return None, 'found %d Sony gamepads, need exactly one' % len(pads)
    try:
        return os.open(pads[0], os.O_RDONLY | os.O_NONBLOCK), None
    except OSError as e:
        return None, 'cannot open %s (%s)' % (pads[0], e.strerror)


def released(report):
    """Return True if no button is down, None if this is not the short Bluetooth report."""
    if len(report) != 10 or report[0] != 1:
        return None
    return (report[5] & 0xF0) == 0 and report[6] == 0 and (report[7] & 0x01) == 0


class GamepadGuard(Node):
    """Relay the heartbeat while raw reports arrive, otherwise cut it and command zero speed."""

    def __init__(self):
        super().__init__('gamepad_guard')
        self.fd = None
        self.open = False             # True while the heartbeat is passed on
        self.last = b''               # last raw report
        self.quiet = STALL            # s since the last new report
        self.worst = 0.0              # longest silence since the last log line
        self.mute_until = 0.0
        self.stale_until = 0.0
        self.previous = self.noted = self.heard = time.monotonic()
        self.reason = None            # why it is shut, as last logged
        self.heartbeat_pub = self.create_publisher(Float64, 'command_gate/heartbeat_checked', 10)
        self.stop_pub = self.create_publisher(AckermannDriveStamped, 'estop', 10)
        self.create_subscription(Float64, 'command_gate/heartbeat', self.on_heartbeat, 10)

    def on_heartbeat(self, msg):
        if self.open:
            self.heartbeat_pub.publish(msg)

    def read_new_report(self):
        """Return the newest report that differs from the one before it, or None."""
        new = None
        try:
            while self.fd is not None:
                report = os.read(self.fd, 128)
                if not report:
                    raise OSError('end of file')
                if time.monotonic() < self.stale_until:
                    report = self.last
                if report != self.last:
                    new = self.last = report
        except BlockingIOError:
            pass
        except OSError:
            os.close(self.fd)
            self.fd = None
        return new

    def step(self):
        """Wait up to one TICK for reports, then pass the heartbeat on or hold the car."""
        reason = None
        if self.fd is None:
            self.fd, reason = find_pad()
        if self.fd is None:
            time.sleep(TICK)
        else:
            select.select([self.fd], [], [], TICK)
        now = time.monotonic()
        new = self.read_new_report()
        if new and now >= self.mute_until:
            self.worst, self.quiet, self.heard = max(self.worst, self.quiet), 0.0, now
            if not self.open:
                free = released(new)
                if free:
                    self.open, self.worst, self.reason = True, 0.0, None
                    self.get_logger().info(
                        'gamepad reporting, all buttons released: heartbeat passed on')
                elif free is None:
                    reason = 'unknown report format (is the gamepad on a USB cable?)'
                else:
                    reason = 'waiting for all buttons to be released'
        else:
            self.quiet += min(now - self.previous, TICK)
            if self.quiet >= STALL or now - self.heard >= LIMIT:
                self.open = False
                reason = reason or 'gamepad silent'
        self.previous = now
        if not self.open:
            zero = AckermannDriveStamped()
            zero.header.stamp = self.get_clock().now().to_msg()
            self.stop_pub.publish(zero)
        self.report(now, reason)

    def report(self, now, reason):
        """Log every new reason for holding the car, and a reminder every REMIND seconds."""
        due = now - self.noted > REMIND
        if not self.open and reason and (due or reason != self.reason):
            self.get_logger().error('car held still: ' + reason)
            self.reason, self.noted = reason, now
        elif self.open and due:
            self.get_logger().info('longest silence in the last %.0f s: %.2f s'
                                   % (REMIND, max(self.worst, self.quiet)))
            self.worst, self.noted = 0.0, now


def main(args=None):
    rclpy.init(args=args)
    node = GamepadGuard()
    signal.signal(signal.SIGUSR1,
                  lambda *_: setattr(node, 'mute_until', time.monotonic() + 5.0))
    signal.signal(signal.SIGUSR2,
                  lambda *_: setattr(node, 'stale_until', time.monotonic() + 5.0))
    try:
        while rclpy.ok():
            node.step()
            rclpy.spin_once(node, timeout_sec=0)
            time.sleep(0.01)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
