"""Read-only runtime capability probe; never reads credentials or shell history."""
import json,sys,platform,importlib
out=dict(python=sys.version,executable=sys.executable,platform=platform.platform())
for name in ['numpy','pandas','sklearn','torch','scipy']:
    try:
        m=importlib.import_module(name); out[name]=getattr(m,'__version__','unknown')
        if name=='torch':
            out['cuda_available']=m.cuda.is_available()
            if out['cuda_available']:
                out['gpu']=m.cuda.get_device_name(0)
                x=m.ones((64,64),device='cuda'); out['cuda_smoke']=float((x@x).mean()); m.cuda.empty_cache()
    except Exception as e: out[name+'_error']=str(e)
print(json.dumps(out),flush=True)
