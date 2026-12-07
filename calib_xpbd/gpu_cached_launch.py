"""Experimental host-only argument packing cache; unchanged kernels/check cadence."""
import ctypes as ct
from calib_xpbd.gpu import GPUXPBD as Original

class GPUXPBD(Original):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.d;cache={}
        def call(name,n,*args):
            signature=(name,tuple(type(a) for a in args))
            if signature not in cache:
                if name not in d.functions:
                    fn=ct.c_void_p();d.check(d.get(ct.byref(fn),d.module,name.encode()));d.functions[name]=fn
                values=[type(a)(a.value) for a in args]
                params=(ct.c_void_p*len(args))(*[ct.cast(ct.pointer(a),ct.c_void_p) for a in values])
                cache[signature]=(values,params)
            values,params=cache[signature]
            for target,source in zip(values,args):target.value=source.value
            d.check(d.launch(d.functions[name],(n+127)//128,1,1,128,1,1,0,None,params,None))
        d.call=call
