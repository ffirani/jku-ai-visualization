"""Execute this report using a selected Python kernel without global kernel installation.
Run from an environment containing nbformat, nbclient and jupyter_client:
  python run_notebook.py --kernel-python D:/Conda/envs/ai-vis/python.exe
"""
import argparse
import json
import os
from pathlib import Path
import time
import nbformat
from nbclient import NotebookClient

parser=argparse.ArgumentParser()
parser.add_argument('--kernel-python',required=True)
args=parser.parse_args()
team=Path(__file__).resolve().parent
root=team.parents[1]
kernels=root/'.cache'/'phase2'/'jupyter'/'kernels'/'aivis-phase2'
kernels.mkdir(parents=True,exist_ok=True)
(kernels/'kernel.json').write_text(json.dumps({'argv':[str(Path(args.kernel_python).resolve()),'-m','ipykernel_launcher','-f','{connection_file}'],
    'display_name':'AI Visualization Phase II','language':'python'}),encoding='utf-8')
os.environ['JUPYTER_PATH']=str(kernels.parents[1])+os.pathsep+os.environ.get('JUPYTER_PATH','')
path=team/'phase2_ai_pair.ipynb'
notebook=nbformat.read(path,as_version=4)
nbformat.validate(notebook)
start=time.monotonic()
try:
    NotebookClient(notebook,timeout=3600,kernel_name='aivis-phase2',resources={'metadata':{'path':str(team)}}).execute()
finally:
    nbformat.write(notebook,path)
print(f'Executed {path.name} in {time.monotonic()-start:.1f} seconds',flush=True)
