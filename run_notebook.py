import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
os.chdir(root)
path = root / 'HW1_Regression_completed.ipynb'
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(root)}})
client.on_cell_start = lambda cell, cell_index: print(f'Ячейка {cell_index + 1}/{len(notebook.cells)}', flush=True)
client.create_kernel_manager()
client.km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print('Ноутбук выполнен, результаты сохранены:', path)
