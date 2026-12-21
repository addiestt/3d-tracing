"""Optional environment diagnosis; run with .venv/Scripts/python.exe check_setup.py"""
import sys
import importlib.util
print('Python:',sys.version.split()[0])
print('Interpreter:',sys.executable)
for name in ['cv2','numpy','torch','transformers','PySide6','pyqtgraph','OpenGL','PIL']:
    print(f'{name:12s}:', 'installed' if importlib.util.find_spec(name) is not None else 'MISSING')
if importlib.util.find_spec('torch') is not None:
    import torch
    print('CUDA available:',torch.cuda.is_available())
    if torch.cuda.is_available():
        print('CUDA GPU:',torch.cuda.get_device_name(0))
