"""本地显卡用的等式实现，不改原工程。只在全部 SSM 参数冻结、float32、状态宽度 16 时使用。
每 16 个 CUDA 线程共同处理一个序列通道，按时间正序计算 h，倒序传播伴随梯度。
对外仅需要输入激活 u, delta, B, C 的导数。不能用于全参数训练。启用前须通过原 PyTorch 对照。
"""
import ctypes as ct
from pathlib import Path
import torch
from torch.autograd import Function
import models.selective_ssm as ssm
reference=ssm.selective_scan_torch
SRC=r"""
// 16 个状态的内积，限制在同一组内。无需原子加，重复运行时求和顺序固定。
__device__ float reduce16(float v) {
  for(int i=8;i>0;i/=2)v+=__shfl_xor_sync(0xffffffff,v,i,16);
  return v;
}
__device__ float soft(float x){return x>20.f?x:log1pf(expf(x));}
extern "C" __global__ void fwd(float *u,float *d,float *a,float *b,float *c,float *skip,float *bias,
        float *hist,float *out,int n,int length,int width){
    int i=blockIdx.x*blockDim.x+threadIdx.x, seq=i>>4, j=i&15;
    if(seq>=n*width)return;
    int z=seq/width,e=seq%width;
    float h=0,aa=a[e*16+j],bs=bias[e],sk=skip[e];
    for(int t=0;t<length;++t){
        int l=z*length+t,k=l*width+e,m=l*16+j;
        float x=u[k],dt=soft(d[k]+bs);
        h=expf(aa*dt)*h+dt*b[m]*x;
        hist[k*16+j]=h;
        float y=reduce16(c[m]*h);
        if(j==0)out[k]=y+sk*x;
    }
}
extern "C" __global__ void bwd(float *u,float *d,float *a,float *b,float *c,float *skip,float *bias,
        float *hist,float *gy,float *gu,float *gd,float *gb,float *gc,int n,int length,int width){
    int i=blockIdx.x*blockDim.x+threadIdx.x, seq=i>>4,j=i&15;
    if(seq>=n*width)return;
    int z=seq/width,e=seq%width;
    float dh=0,aa=a[e*16+j],bs=bias[e],sk=skip[e];
    for(int t=length-1;t>=0;--t){
        int l=z*length+t,k=l*width+e,m=l*16+j;
        float x=u[k],v=d[k]+bs,dt=soft(v),r=expf(aa*dt),g=gy[k];
        float prev=t==0?0.f:hist[(k-width)*16+j];
        dh+=c[m]*g;
        gc[k*16+j]=hist[k*16+j]*g;
        gb[k*16+j]=x*dt*dh;
        float dx=reduce16(dh*dt*b[m]),ddt=reduce16(dh*(aa*r*prev+b[m]*x));
        if(j==0){gu[k]=dx+sk*g; gd[k]=ddt*(v>20.f?1.f:1.f/(1.f+expf(-v)));}
        dh*=r;
    }
}
"""
def check(x):
    if x!=0:raise RuntimeError('CUDA runtime status '+str(x))
class Kernels:
    def __init__(self):
        self.lib=ct.WinDLL(str(next((Path(torch.__file__).parent/'lib').glob('nvrtc64_*.dll'))))
        self.cuda=ct.WinDLL('nvcuda.dll')
        prog=ct.c_void_p();lib=self.lib
        check(lib.nvrtcCreateProgram(ct.byref(prog),SRC.encode(),b'local_ssm16.cu',0,None,None))
        opt=(ct.c_char_p*2)(b'--gpu-architecture=compute_75',b'--fmad=false')
        err=lib.nvrtcCompileProgram(prog,len(opt),opt)
        size=ct.c_size_t()
        if err:
            lib.nvrtcGetProgramLogSize(prog,ct.byref(size))
            msg=ct.create_string_buffer(size.value);lib.nvrtcGetProgramLog(prog,msg)
            raise RuntimeError(msg.value.decode())
        check(lib.nvrtcGetPTXSize(prog,ct.byref(size)))
        code=ct.create_string_buffer(size.value);check(lib.nvrtcGetPTX(prog,code))
        check(lib.nvrtcDestroyProgram(ct.byref(prog)))
        self.module=ct.c_void_p()
        check(self.cuda.cuModuleLoadData(ct.byref(self.module),code))
        self.func={}
        for name in ('fwd','bwd'):
            f=ct.c_void_p();check(self.cuda.cuModuleGetFunction(ct.byref(f),self.module,name.encode()));self.func[name]=f
    def call(self,name,*tensors):
        n,l,e=tensors[0].shape
        assert e%2==0 and all(t.is_contiguous() and t.is_cuda and t.dtype==torch.float32 for t in tensors)
        params=[ct.c_void_p(t.data_ptr()) for t in tensors]+[ct.c_int(i) for i in (n,l,e)]
        argv=(ct.c_void_p*len(params))(*(ct.addressof(v) for v in params))
        check(self.cuda.cuLaunchKernel(self.func[name],(n*e+7)//8,1,1,128,1,1,0,ct.c_void_p(torch.cuda.current_stream().cuda_stream),argv,None))
kernel=None
class Scan(Function):
    @staticmethod
    def forward(ctx,u,d,a,b,c,skip,bias):
        global kernel
        if kernel is None:kernel=Kernels()
        v=[z.contiguous() for z in (u,d,a,b,c,skip,bias)]
        hist=u.new_empty(*u.shape,16);out=u.new_empty(u.shape)
        kernel.call('fwd',*v,hist,out)
        ctx.save_for_backward(*v,hist)
        return out
    @staticmethod
    def backward(ctx,gy):
        v=ctx.saved_tensors;u=v[0];h=v[-1]
        du,dd=torch.empty_like(u),torch.empty_like(u)
        db,dc=torch.empty_like(h),torch.empty_like(h)
        kernel.call('bwd',*v,gy.contiguous(),du,dd,db,dc)
        return du,dd,None,db.sum(2),dc.sum(2),None,None
def fast(u,delta,a,b,c,skip,delta_bias,**kwargs):
    assert not any(v.requires_grad for v in (a,skip,delta_bias))
    assert b.shape==c.shape==(*u.shape[:2],16) and a.shape==(u.shape[2],16)
    return Scan.apply(u,delta,a,b,c,skip,delta_bias)
def activate(enabled):
    ssm.selective_scan_torch=fast if enabled else reference
def validate():
    # 在实际的两级空间、通道序列长度上核对前向与反向，不用测试集校准。
    checks=[]
    torch.manual_seed(1707)
    for length,e in [(1024,84),(128,256),(256,170),(256,64)]:
        def rand(w):return torch.randn(2,length,w,device='cuda',requires_grad=True)
        u,d,b,c=rand(e),rand(e),rand(16),rand(16)
        a=-torch.arange(1,17,device='cuda',dtype=torch.float).repeat(e,1);sk=torch.ones_like(a[:,0]);bs=-torch.rand_like(sk)*4-2
        grad=torch.randn_like(u)
        def ev(f):
            y=f(u,d,a,b,c,sk,bs)
            return [y.detach(),*torch.autograd.grad(y,(u,d,b,c),grad)]
        p,q=ev(reference),ev(fast)
        for name,x,y in zip(('out','du','ddelta','db','dc'),p,q):
            diff=(x-y).abs().max().item()
            rel=((x-y).norm()/x.norm()).item()
            assert rel<2.e-5,(name,diff,rel)
            checks.append(dict(length=length,width=e,term=name,maxabs=diff,relative_L2=rel))
    return checks
if __name__=='__main__':
    from paths16 import *
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    q=validate();save(OUT/'scan_check.json',q)
    print('PASS',max(x['relative_L2'] for x in q))
