import sys
from pathlib import Path
import runpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff import controlled
from measurement.request_guard import install
install(controlled)
runpy.run_module('handoff.finishable_study',run_name='__main__')
