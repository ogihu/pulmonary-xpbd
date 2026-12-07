"""Minimal CUDA Driver + NVRTC runtime; no full CUDA toolkit dependency."""
import ctypes as c
import os
from pathlib import Path
import numpy as np


def compile_cuda(source):
    folder=Path(__file__).resolve().parents[1]/'.gpu_nvrtc'/'nvidia'/'cuda_nvrtc'/'bin'
    directory=os.add_dll_directory(str(folder));builtins=c.WinDLL(str(folder/'nvrtc-builtins64_129.dll'));lib=c.WinDLL(str(folder/'nvrtc64_120_0.dll'))
    def bind(name,args):
        fn=getattr(lib,name);fn.argtypes=args;fn.restype=c.c_int;return fn
    create=bind('nvrtcCreateProgram',[c.POINTER(c.c_void_p),c.c_char_p,c.c_char_p,c.c_int,c.c_void_p,c.c_void_p])
    compile_=bind('nvrtcCompileProgram',[c.c_void_p,c.c_int,c.POINTER(c.c_char_p)])
    size=bind('nvrtcGetPTXSize',[c.c_void_p,c.POINTER(c.c_size_t)]);get=bind('nvrtcGetPTX',[c.c_void_p,c.c_void_p])
    logsize=bind('nvrtcGetProgramLogSize',[c.c_void_p,c.POINTER(c.c_size_t)]);logget=bind('nvrtcGetProgramLog',[c.c_void_p,c.c_void_p]);destroy=bind('nvrtcDestroyProgram',[c.POINTER(c.c_void_p)])
    program=c.c_void_p()
    if create(c.byref(program),source.encode(),b'pulmonary.cu',0,None,None):raise RuntimeError('NVRTC program creation failed')
    try:
        options=(c.c_char_p*3)(b'--gpu-architecture=compute_86',b'--std=c++14',b'--fmad=false');code=compile_(program,len(options),options)
        n=c.c_size_t();logsize(program,c.byref(n));log=c.create_string_buffer(n.value);logget(program,log)
        if code:raise RuntimeError('NVRTC compilation: '+log.value.decode(errors='replace'))
        if size(program,c.byref(n)):raise RuntimeError('NVRTC PTX size');ptx=None
        ptx=c.create_string_buffer(n.value)
        if get(program,ptx):raise RuntimeError('NVRTC PTX extraction')
        return ptx.raw
    finally:destroy(c.byref(program));directory.close()


class CUDA:
    def __init__(self,source):
        self.dll=c.WinDLL('nvcuda.dll');self.buffers=[];self.functions={}
        def bind(name,args):
            fn=getattr(self.dll,name);fn.argtypes=args;fn.restype=c.c_int;return fn
        self.init=bind('cuInit',[c.c_uint]);deviceget=bind('cuDeviceGet',[c.POINTER(c.c_int),c.c_int])
        create=bind('cuCtxCreate_v2',[c.POINTER(c.c_void_p),c.c_uint,c.c_int]);self.destroy=bind('cuCtxDestroy_v2',[c.c_void_p])
        load=bind('cuModuleLoadData',[c.POINTER(c.c_void_p),c.c_void_p]);self.get=bind('cuModuleGetFunction',[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p])
        self.alloc=bind('cuMemAlloc_v2',[c.POINTER(c.c_uint64),c.c_size_t]);self.free=bind('cuMemFree_v2',[c.c_uint64])
        self.h2d=bind('cuMemcpyHtoD_v2',[c.c_uint64,c.c_void_p,c.c_size_t]);self.d2h=bind('cuMemcpyDtoH_v2',[c.c_void_p,c.c_uint64,c.c_size_t])
        self.d2d=bind('cuMemcpyDtoD_v2',[c.c_uint64,c.c_uint64,c.c_size_t])
        self.memset=bind('cuMemsetD8_v2',[c.c_uint64,c.c_ubyte,c.c_size_t]);self.sync=bind('cuCtxSynchronize',[])
        self.launch=bind('cuLaunchKernel',[c.c_void_p,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_void_p,c.POINTER(c.c_void_p),c.c_void_p])
        self.check(self.init(0));device=c.c_int();self.check(deviceget(c.byref(device),0));self.context=c.c_void_p();self.check(create(c.byref(self.context),0,device))
        self.module=c.c_void_p();ptx=c.create_string_buffer(compile_cuda(source));self.check(load(c.byref(self.module),c.cast(ptx,c.c_void_p)))
    @staticmethod
    def check(error):
        if error:raise RuntimeError(f'CUDA driver error {error}')
    def upload(self,array):
        array=np.ascontiguousarray(array);ptr=c.c_uint64();self.check(self.alloc(c.byref(ptr),array.nbytes));self.buffers.append(ptr);self.copy(ptr,array);return ptr
    def copy(self,ptr,array):
        array=np.ascontiguousarray(array);self.check(self.h2d(ptr,array.ctypes.data_as(c.c_void_p),array.nbytes))
    def download(self,ptr,n):
        array=np.empty(n,dtype=np.float64);self.check(self.d2h(array.ctypes.data_as(c.c_void_p),ptr,array.nbytes));return array
    def call(self,name,n,*args):
        if name not in self.functions:
            fn=c.c_void_p();self.check(self.get(c.byref(fn),self.module,name.encode()));self.functions[name]=fn
        params=(c.c_void_p*len(args))(*[c.cast(c.pointer(a),c.c_void_p) for a in args])
        self.check(self.launch(self.functions[name],(n+127)//128,1,1,128,1,1,0,None,params,None))
    def close(self):
        for ptr in self.buffers:self.check(self.free(ptr))
        self.buffers=[];self.check(self.destroy(self.context))
