"""Run and retain the executable scientific test suite."""
from pathlib import Path
import subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
env=dict(os.environ);env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
run=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,env=env,capture_output=True,text=True)
text=run.stdout+run.stderr
(ROOT/'results/unit_tests.log').write_text(text)
print(text,end='');raise SystemExit(run.returncode)
