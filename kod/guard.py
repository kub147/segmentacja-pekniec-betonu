"""Ochrona laptopa z macOS podczas treningu: przerwy przy przegrzaniu i przy slabej baterii.

Na innych systemach nic nie robi.
"""
import ctypes
import ctypes.util
import re
import subprocess
import sys
import time

MAC = sys.platform == "darwin"
NAMES = ["nominal", "fair", "serious", "critical"]


def thermal_state():
    """0 nominal, 1 fair, 2 serious, 3 critical (NSProcessInfo.thermalState)."""
    if not MAC:
        return 0
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.cast(objc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p))
        send_i = ctypes.cast(objc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p))
        info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        return int(send_i(info, objc.sel_registerName(b"thermalState")))
    except Exception as e:
        print(f"[guard] nie umiem odczytac temperatury: {e}", flush=True)
        return 0


def battery():
    """(na_ladowarce, procent)"""
    if not MAC:
        return True, 100
    try:
        t = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
        return "AC Power" in t, int(re.search(r"(\d+)%", t).group(1))
    except Exception as e:
        print(f"[guard] nie umiem odczytac baterii: {e}", flush=True)
        return True, 100


class Guard:
    """Wolaj .check() co kilkadziesiat krokow. Zwraca sekundy przerwy (nie wliczane do czasu epoki)."""

    def __init__(self, log=print):
        self.log, self.worst, self.paused = log, 0, 0.0

    def check(self):
        t0 = time.time()
        s = thermal_state()
        self.worst = max(self.worst, s)
        if s >= 2:
            self.log(f"[guard] temperatura: {NAMES[s]}, przerwa na ostygniecie")
            while thermal_state() >= 1 and time.time() - t0 < 600:
                time.sleep(15)
        ac, pct = battery()
        if not ac and pct < 25:
            self.log(f"[guard] bateria {pct}% bez ladowarki, czekam na ladowarke")
            while not battery()[0]:
                time.sleep(30)
        dt = time.time() - t0
        if dt > 5:
            self.paused += dt
        return dt
