"""Tiny long-lived probe for the pane's API indicator: prints one state line per second.

    ok        KiCad's API answers board requests (live edits will work)
    busy      KiCad answers but refuses board requests (an interactive tool such as routing is active, or a dialog)
    wrong     the API serves a different board than the pane's (a second KiCad owns the API)
    down      no API connection

Run with KiCad 10's python.exe: api_probe.py <pane board file>. Exits when the pane stops reading stdout.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))

from kipy import KiCad  # noqa: E402
from kipy.proto.common.types import KiCadObjectType  # noqa: E402


def norm(p):
    return os.path.normcase(os.path.normpath(p)) if p else ""


def main():
    want = norm(sys.argv[1]) if len(sys.argv) > 1 else ""
    k = None
    while True:
        try:
            if k is None:
                k = KiCad(client_name="claude-pane-probe", timeout_ms=1500)
            b = k.get_board()
            d = b.document
            if want and norm(os.path.join(d.project.path, d.board_filename)) != want:
                state = "wrong"
            else:
                # get_items is what the edit tools need and is refused while a tool is active (get_nets and
                # get_selection are not); groups are few, so this is cheap
                b.get_items(types=[KiCadObjectType.KOT_PCB_GROUP])
                state = "ok"
        except Exception as e:
            state = "busy" if "busy" in str(e).lower() else "down"
            if state == "down":
                k = None
        try:
            sys.stdout.write(state + "\n")
            sys.stdout.flush()
        except (OSError, ValueError):
            return  # the pane is gone
        time.sleep(1.0)


if __name__ == "__main__":
    main()
