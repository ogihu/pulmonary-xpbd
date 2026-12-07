"""Dependency-free CUDA-driver FP64 SpMV/host-CG feasibility experiment.

PTX is compiled by the installed driver. Includes per-iteration PCIe copies;
this is a hybrid probe on the preserved planar fixture, not production GPU XPBD.
"""
import ctypes as c
import json,struct,argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg,LinearOperator

PTX=r'''
.version 6.0
.target sm_60
.address_size 64
.visible .entry spmv(.param .u32 n,.param .u64 row,.param .u64 col,.param .u64 val,.param .u64 x,.param .u64 y){
.reg .pred %p<3>;
.reg .b32 %r<12>;
.reg .b64 %a<15>;
.reg .f64 %d<4>;
ld.param.u32 %r0,[n];
mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x;
mad.lo.u32 %r4,%r1,%r2,%r3;
setp.ge.u32 %p0,%r4,%r0; @%p0 bra DONE;
ld.param.u64 %a0,[row];ld.param.u64 %a1,[col];ld.param.u64 %a2,[val];ld.param.u64 %a3,[x];ld.param.u64 %a4,[y];
mul.wide.u32 %a5,%r4,4;add.u64 %a6,%a0,%a5;
ld.global.u32 %r5,[%a6];ld.global.u32 %r6,[%a6+4];
mov.f64 %d0,0d0000000000000000;
LOOP:
setp.ge.u32 %p1,%r5,%r6; @%p1 bra STORE;
mul.wide.u32 %a7,%r5,4;add.u64 %a8,%a1,%a7;ld.global.u32 %r7,[%a8];
mul.wide.u32 %a9,%r5,8;add.u64 %a10,%a2,%a9;ld.global.f64 %d1,[%a10];
mul.wide.u32 %a11,%r7,8;add.u64 %a12,%a3,%a11;ld.global.f64 %d2,[%a12];
fma.rn.f64 %d0,%d1,%d2,%d0;add.u32 %r5,%r5,1;bra LOOP;
STORE:
mul.wide.u32 %a13,%r4,8;add.u64 %a14,%a4,%a13;st.global.f64 [%a14],%d0;
DONE:ret;
}
'''


class DriverMatrix:
    def __init__(self,matrix):
        self.cuda=c.WinDLL('nvcuda.dll');self.buffers=[]
        def bind(name,args):
            function=getattr(self.cuda,name);function.argtypes=args;function.restype=c.c_int;return function
        self.init=bind('cuInit',[c.c_uint]);self.device=bind('cuDeviceGet',[c.POINTER(c.c_int),c.c_int])
        self.create=bind('cuCtxCreate_v2',[c.POINTER(c.c_void_p),c.c_uint,c.c_int]);self.destroy=bind('cuCtxDestroy_v2',[c.c_void_p])
        self.load=bind('cuModuleLoadData',[c.POINTER(c.c_void_p),c.c_void_p]);self.get=bind('cuModuleGetFunction',[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p])
        self.alloc=bind('cuMemAlloc_v2',[c.POINTER(c.c_uint64),c.c_size_t]);self.free=bind('cuMemFree_v2',[c.c_uint64])
        self.h2d=bind('cuMemcpyHtoD_v2',[c.c_uint64,c.c_void_p,c.c_size_t]);self.d2h=bind('cuMemcpyDtoH_v2',[c.c_void_p,c.c_uint64,c.c_size_t])
        self.launch=bind('cuLaunchKernel',[c.c_void_p,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_void_p,c.POINTER(c.c_void_p),c.c_void_p])
        self.check(self.init(0));device=c.c_int();self.check(self.device(c.byref(device),0));self.context=c.c_void_p();self.check(self.create(c.byref(self.context),0,device))
        self.module=c.c_void_p();ptx=c.create_string_buffer(PTX.encode());self.check(self.load(c.byref(self.module),c.cast(ptx,c.c_void_p)))
        self.kernel=c.c_void_p();self.check(self.get(c.byref(self.kernel),self.module,b'spmv'));self.n=matrix.shape[0]
        self.rows=self.upload(matrix.indptr.astype(np.int32));self.columns=self.upload(matrix.indices.astype(np.int32));self.values=self.upload(matrix.data.astype(np.float64))
        self.x=self.upload(np.zeros(self.n));self.y=self.upload(np.zeros(self.n));self.output=np.empty(self.n)
        self.arguments=[c.c_uint(self.n),self.rows,self.columns,self.values,self.x,self.y]
        self.parameters=(c.c_void_p*len(self.arguments))(*[c.cast(c.pointer(v),c.c_void_p) for v in self.arguments])
    def check(self,error):
        if error:raise RuntimeError(f'CUDA driver error {error}')
    def upload(self,array):
        array=np.ascontiguousarray(array);pointer=c.c_uint64();self.check(self.alloc(c.byref(pointer),array.nbytes));self.buffers.append(pointer)
        self.check(self.h2d(pointer,array.ctypes.data_as(c.c_void_p),array.nbytes));return pointer
    def matvec(self,value):
        value=np.ascontiguousarray(value,dtype=np.float64);self.check(self.h2d(self.x,value.ctypes.data_as(c.c_void_p),value.nbytes))
        self.check(self.launch(self.kernel,(self.n+127)//128,1,1,128,1,1,0,None,self.parameters,None))
        self.check(self.d2h(self.output.ctypes.data_as(c.c_void_p),self.y,self.output.nbytes));return self.output.copy()
    def close(self):
        for pointer in self.buffers:self.check(self.free(pointer))
        self.check(self.destroy(self.context))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--full-3d',action='store_true');parser.add_argument('--repeats',type=int,default=3);args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];out=root/'03_분석결과'/'09_verified_upgrade'
    with (root/'PulseOrganSim'/'Assets'/'Models'/'PatientRuntime.bytes').open('rb') as f:
        magic,patient,nodes,n,nnz,nt,dt,damping=struct.unpack('<6i2d',f.read(40));signature=f.read(64).decode();f.seek(nodes*3*8+nt*4+n*4,1)
        rows=np.fromfile(f,dtype='<i4',count=n+1);cols=np.fromfile(f,dtype='<i4',count=nnz);values=np.fromfile(f,dtype='<f8',count=nnz)
        mass=np.fromfile(f,dtype='<f8',count=n);force=np.fromfile(f,dtype='<f8',count=n)
    matrix=csr_matrix((values,cols,rows),shape=(n,n));inverse=1/matrix.diagonal();pre=LinearOperator(matrix.shape,matvec=lambda x:inverse*x)
    if args.full_3d:
        import yaml
        from scipy.sparse import diags
        from .project_paths import dataset_root
        from .vtk_loader import build_xpbd_mesh
        from .patient_reduced import PROBLEM_3D
        from .verified_linear import reduced_stiffness
        code=root/'02_분석코드';source=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
        mesh=build_xpbd_mesh(source,9);system,load,contract=PROBLEM_3D.build(mesh);k,free=reduced_stiffness(system)
        matrix=k+diags(1/system.inverse_mass[free]/PROBLEM_3D.dt_seconds**2);force=load.ravel()[free]
        n=matrix.shape[0];nnz=matrix.nnz;inverse=1/matrix.diagonal();pre=LinearOperator(matrix.shape,matvec=lambda x:inverse*x)
        print(f'3D FP64 GPU probe: {n} DOFs, {nnz} nonzeros',flush=True)
    started=perf_counter();device=DriverMatrix(matrix);setup=perf_counter()-started
    operator=LinearOperator(matrix.shape,matvec=device.matvec,dtype=np.float64);cpu=[];gpu=[]
    for repeat in range(args.repeats):
        started=perf_counter();expected,info=cg(matrix,force,M=pre,rtol=1e-8,atol=0,maxiter=5000);cpu.append(perf_counter()-started)
        if info:raise RuntimeError('CPU CG failed')
        started=perf_counter();actual,info=cg(operator,force,M=pre,rtol=1e-8,atol=0,maxiter=5000);gpu.append(perf_counter()-started)
        if info:raise RuntimeError('Hybrid GPU CG failed')
    error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected));residual=float(np.linalg.norm(matrix@actual-force)/np.linalg.norm(force));device.close()
    report={'passed':error<=1e-6 and residual<=1e-7,'scope':'preserved_planar_fixture_FP64_host_CG_with_GPU_SpMV_not_production_3D_XPBD',
            'free_dofs':n,'matrix_nonzeros':nnz,'CPU_CG_seconds':cpu,'hybrid_GPU_CG_seconds':gpu,
            'median_speedup':float(np.median(cpu)/np.median(gpu)),'GPU_context_JIT_upload_seconds':setup,
            'relative_displacement_difference':error,'relative_residual':residual,
            'per_iteration_host_device_transfer_included':True,'rendering_included':False}
    if args.full_3d:report['scope']='matched_full_3d_linear_one_step_FP64_host_CG_with_GPU_SpMV_not_nonlinear_or_runtime_FPS'
    name='gpu_driver_3d_probe.json' if args.full_3d else 'gpu_driver_probe.json'
    (out/name).write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
