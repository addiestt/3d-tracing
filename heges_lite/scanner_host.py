"""Heges Lite scanner adapter: v1.0.3 balanced sculpt first, explicit legacy options.

F9 or toolbar button closes scanner, fully releases webcam, then launcher starts
Finger VFX. Without launcher's special exit-code handling this just exits.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets

EXIT_FINGER = 23


def load_scanner(legacy=False):
    # --legacy gives an immediate rollback without editing or deleting files.
    names = (('live_surface_v08.py', 'stable_scanner_v08.py') if legacy else ('live_surface_v103.py','live_surface_v102.py',))
    script = next((Path(__file__).with_name(name) for name in names
                   if Path(__file__).with_name(name).exists()), None)
    if script is None:
        raise FileNotFoundError(f'Missing scanner script. Tried: {names}')
    spec=importlib.util.spec_from_file_location('heges_selected_scanner',script)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module  # required for dataclasses in imported script
    spec.loader.exec_module(module)
    return module


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-import',action='store_true')
    parser.add_argument('--legacy',action='store_true',help='Use original v0.8 scanner')
    args=parser.parse_args()
    if args.check_import:
        module=load_scanner(args.legacy)
        print(f'Scanner ready: {module.__file__}')
        return 0
    module=load_scanner(args.legacy)
    app=QtWidgets.QApplication(sys.argv[:1])
    window=module.App()
    to_finger={'value':False}

    def switch():
        to_finger['value']=True
        window.close()  # stops/joins the scanner's camera worker

    bar=QtWidgets.QToolBar('Mode switching')
    bar.setMovable(False)
    button=QtWidgets.QPushButton('Switch to Finger VFX  [F9]')
    button.clicked.connect(switch)
    bar.addWidget(button)
    window.addToolBar(QtCore.Qt.ToolBarArea.TopToolBarArea,bar)
    shortcut=QtGui.QShortcut(QtGui.QKeySequence('F9'),window)
    shortcut.activated.connect(switch)
    window.show()
    app.exec()
    return EXIT_FINGER if to_finger['value'] else 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print(f'Scanner startup failed: {type(error).__name__}: {error}',file=sys.stderr,flush=True)
        raise
