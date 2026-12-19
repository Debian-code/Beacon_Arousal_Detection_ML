"""Keep Windows from idle-sleeping while a long run is in progress.

Uses SetThreadExecutionState: the request ends automatically with the process, and the
power settings of the machine are not changed. (Closing the lid still sleeps the laptop.)
On "modern standby" laptops the machine sleeps as soon as the screen turns off, so the
display must be kept on too (ES_DISPLAY_REQUIRED), not only the system.
"""
import sys

ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


def keep_awake() -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
