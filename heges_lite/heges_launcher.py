"""Heges Lite v1.1 Home — only one camera-owning child process at a time.

Run: python heges_launcher.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets

HERE=Path(__file__).resolve().parent

class Home(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Heges Lite v1.1 — Rendered Mesh + Advanced Finger VFX')
        self.resize(590,390)
        self.setStyleSheet('''
            QWidget {background:#111921;color:#eaf1f7;font:13px 'Segoe UI';}
            QPushButton {background:#263f57;color:#fff;border:0;border-radius:10px;
                         padding:16px;text-align:left;font-size:15px;}
            QPushButton:hover{background:#385d7e;}
            QLabel#title {font-size:28px;font-weight:bold;}
            QLabel#hint {color:#b8c8d7;}
        ''')
        lay=QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(30,30,30,30)
        lay.setSpacing(14)
        title=QtWidgets.QLabel('HEGES LITE   /   v1.1')
        title.setObjectName('title')
        lay.addWidget(title)
        subtitle=QtWidgets.QLabel('Choose your mode. Only one mode uses the webcam at a time.')
        subtitle.setObjectName('hint')
        subtitle.setWordWrap(True)
        lay.addWidget(subtitle)
        self.scan=QtWidgets.QPushButton('3D Scanner     ·     Geometry-only rendered sculpt + White Points')
        self.hand=QtWidgets.QPushButton('Finger VFX     ·     Advanced two-hand tracking + fullscreen portal')
        self.demo=QtWidgets.QPushButton('Test Finger VFX     ·     No camera required')
        for button in (self.scan,self.hand,self.demo):lay.addWidget(button)
        self.status=QtWidgets.QLabel('Ready. F9 switches modes; Esc exits Finger VFX to Home.')
        self.status.setObjectName('hint')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addStretch(1)
        self.process=QtCore.QProcess(self)
        self.process.setWorkingDirectory(str(HERE))
        self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.process.readyReadStandardOutput.connect(self.capture_output)
        self.current_mode=None
        self.logs=[]
        self.scan.clicked.connect(lambda:self.launch('scanner'))
        self.hand.clicked.connect(lambda:self.launch('finger'))
        self.demo.clicked.connect(lambda:self.launch('demo'))

    def launch(self,mode):
        if self.process.state()!=QtCore.QProcess.ProcessState.NotRunning:return
        filename='scanner_host.py' if mode=='scanner' else 'finger_vfx.py'
        if not (HERE/filename).exists():
            self.status.setText(f'Missing {filename} in launcher folder')
            return
        # Finger mode has its own environment so MediaPipe cannot change the
        # existing Torch / depth-scanner packages in your working .venv.
        if mode in ('finger','demo'):
            finger_python=HERE/'.venv_finger'/'Scripts'/'python.exe'
            if not finger_python.exists():
                self.status.setText('First create .venv_finger and install requirements_v09.txt (see README).')
                return
            interpreter=str(finger_python)
        else:
            interpreter=sys.executable
        self.current_mode=mode
        self.logs=[]
        self.status.setText(f'Starting {mode}...')
        self.process.start(interpreter,[str(HERE/filename)]+(['--demo'] if mode=='demo' else []))
        self.hide()

    def capture_output(self):
        data=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
        self.logs.append(data)
        # Prevent unlimited memory usage while streaming subprocess output.
        if len(self.logs)>100:self.logs=self.logs[-50:]
        if data.strip():print(f'[{self.current_mode}] {data}',end='',flush=True)

    def finished(self,exit_code,exit_status):
        mode=self.current_mode
        self.current_mode=None
        if mode=='scanner' and exit_code==23:
            self.launch('finger')
            return
        if mode=='finger' and exit_code==24:
            self.launch('scanner')
            return
        self.show()
        self.raise_()
        self.activateWindow()
        if exit_code==0:
            self.status.setText('Returned to Home. Choose a mode.')
        else:
            tail=''.join(self.logs)[-1100:]
            self.status.setText(f'{mode} ended (code {exit_code}). Check terminal.\n{tail}')

    def process_error(self,_):
        self.status.setText('Could not start the mode: '+self.process.errorString())
        self.show()

    def closeEvent(self,event):
        if self.process.state()!=QtCore.QProcess.ProcessState.NotRunning:
            QtWidgets.QMessageBox.information(self,'Close active mode',
                'Close the active Scanner or Finger VFX window first, then exit Home.')
            event.ignore()
            return
        super().closeEvent(event)

if __name__=='__main__':
    app=QtWidgets.QApplication(sys.argv)
    window=Home()
    window.show()
    sys.exit(app.exec())
