"""!
@brief Worker process for extensions that must not share the main interpreter (module_3_qaoa).
       Started by module_interface._IsolatedModule; never imported or run by hand.

Protocol: the parent writes pickled (attr, args, kwargs) requests to our stdin; we write a
pickled ("ok", value) or ("err", exception) reply for each. attr None lists the module's
public names. The reply channel is a private duplicate of stdout, and fd 1 is pointed at
stderr, so anything the native code prints cannot corrupt the protocol.
@see docs/modules/module-interface.md
"""
from __future__ import annotations

import os
import pickle
import sys


def main() -> int:
    name = sys.argv[1]
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    requests = sys.stdin.buffer

    from module_interface import _preload_cudaq  # python/ is on sys.path: it holds this file
    import importlib

    module = None
    while True:
        try:
            attr, args, kwargs = pickle.load(requests)
        except EOFError:
            return 0
        try:
            if module is None:
                _preload_cudaq(name)
                module = importlib.import_module(name)
            if attr is None:
                value = [a for a in dir(module) if not a.startswith("_")]
            else:
                value = getattr(module, attr)(*args, **kwargs)
            reply = ("ok", value)
        except Exception as exc:  # noqa: BLE001 -- every error goes back to the caller
            reply = ("err", exc)
        try:
            payload = pickle.dumps(reply)
        except Exception as exc:  # noqa: BLE001 -- e.g. an unpicklable exception
            payload = pickle.dumps(("err", RuntimeError(f"{type(exc).__name__}: {reply[1]!r}")))
        replies.write(payload)
        replies.flush()


if __name__ == "__main__":
    sys.exit(main())
