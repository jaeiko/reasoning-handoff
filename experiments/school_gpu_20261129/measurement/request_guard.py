import hashlib
import importlib
import inspect

IMPLEMENTATIONS = {'58b9cf837e697c3d892c90863c4ada107f6e635b5ac8fca5e0febd877a0cef71': 'request_8fbd2d0', '6f9b96aee38e83bf449f0acd326470201c6a147f969829bf85bf3436dbdfd013': 'request_e6bf3f1'}

def install(controlled):
    if controlled.request.__module__.startswith('measurement.request_'):
        return
    signature=hashlib.sha256(inspect.getsource(controlled.request).encode()).hexdigest()
    if signature not in IMPLEMENTATIONS:
        raise RuntimeError('Unrecognized original request implementation')
    implementation=importlib.import_module('measurement.'+IMPLEMENTATIONS[signature])
    controlled.request=implementation.request
