"""kq.py - import first in every KiCad-python script: silences wx debug-assert popups (kimath overflow etc.)."""
try:
    import wx
    wx.DisableAsserts()
    wx.Log.EnableLogging(False)
except Exception:
    pass
