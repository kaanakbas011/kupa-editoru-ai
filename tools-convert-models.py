import zipfile,pickle,numpy as np,onnx,collections,sys
from onnx import helper,TensorProto,numpy_helper
def load(path):
    z=zipfile.ZipFile(path);pre=z.namelist()[0].split('/')[0]
    class Stor:
        def __init__(s,dt,key):s.dt=dt;s.key=key
    DT={'FloatStorage':np.float32,'HalfStorage':np.float16}
    def rebuild(st,off,size,stride,*a):
        buf=np.frombuffer(z.read(f'{pre}/data/{st.key}'),dtype=st.dt)
        return np.array(np.lib.stride_tricks.as_strided(buf[off:],shape=size,strides=[s*buf.itemsize for s in stride]),dtype=np.float32)
    class U(pickle.Unpickler):
        def find_class(s,mod,name):
            if name=='_rebuild_tensor_v2':return rebuild
            if name=='OrderedDict':return collections.OrderedDict
            if name in DT:return name
            return super().find_class(mod,name)
        def persistent_load(s,pid):return Stor(DT[pid[1]],pid[2])
    sd=U(z.open(f'{pre}/data.pkl')).load()
    return sd.get('params_ema') or sd.get('params') or sd
class G:
    def __init__(s):s.nodes=[];s.inits=[];s.n=0
    def name(s,p='t'):s.n+=1;return f'{p}{s.n}'
    def const(s,arr,fp16=False):
        nm=s.name('k')
        if fp16:
            s.inits.append(numpy_helper.from_array(arr.astype(np.float16),nm+'h'));s.nodes.append(helper.make_node('Cast',[nm+'h'],[nm],to=TensorProto.FLOAT))
        else:s.inits.append(numpy_helper.from_array(arr,nm))
        return nm
    def op(s,t,ins,**kw):o=s.name();s.nodes.append(helper.make_node(t,ins,[o],**kw));return o
    def conv(s,x,w,b):return s.op('Conv',[x,s.const(w,True),s.const(b,True)],pads=[1,1,1,1])
    def lrelu(s,x):return s.op('LeakyRelu',[x],alpha=0.2)
    def save(s,out,path):
        g=helper.make_graph(s.nodes,'sr',[helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,3,'H','W'])],[helper.make_tensor_value_info(out,TensorProto.FLOAT,[1,3,'OH','OW'])],s.inits)
        m=helper.make_model(g,opset_imports=[helper.make_opsetid('',13)]);m.ir_version=8;onnx.checker.check_model(m);onnx.save(m,path)
def srvgg(sd,path):
    g=G();cur='x';idx=sorted({int(k.split('.')[1]) for k in sd})
    for i in idx:
        w=sd[f'body.{i}.weight']
        if w.ndim==4:cur=g.conv(cur,w,sd[f'body.{i}.bias'])
        else:cur=g.op('PRelu',[cur,g.const(w.reshape(-1,1,1),True)])
    ps=g.op('DepthToSpace',[cur],blocksize=4,mode='CRD')
    base=g.op('Resize',['x','',g.const(np.array([1,1,4,4],np.float32))],mode='nearest')
    g.save(g.op('Add',[ps,base]),path)
def rrdb(sd,path,scale):
    g=G();C=lambda x,n:g.conv(x,sd[n+'.weight'],sd[n+'.bias'])
    x='x'
    if scale==2:
        # tek boyutlu girişi kenarı tekrarlayarak çifte tamamla; pixel_unshuffle (torch sırası)
        s=g.op('Shape',['x']);hw=g.op('Slice',[s,g.const(np.array([2],np.int64)),g.const(np.array([4],np.int64))])
        two=g.const(np.array([2,2],np.int64));rem=g.op('Mod',[hw,two])
        pads=g.op('Concat',[g.const(np.array([0,0,0,0,0,0],np.int64)),rem],axis=0)
        xp=g.op('Pad',['x',pads],mode='edge')
        hw2=g.op('Div',[g.op('Add',[hw,rem]),two])
        h2=g.op('Slice',[hw2,g.const(np.array([0],np.int64)),g.const(np.array([1],np.int64))]);w2=g.op('Slice',[hw2,g.const(np.array([1],np.int64)),g.const(np.array([2],np.int64))])
        sh1=g.op('Concat',[g.const(np.array([1,3],np.int64)),h2,g.const(np.array([2],np.int64)),w2,g.const(np.array([2],np.int64))],axis=0)
        r=g.op('Reshape',[xp,sh1]);t=g.op('Transpose',[r],perm=[0,1,3,5,2,4])
        sh2=g.op('Concat',[g.const(np.array([1,12],np.int64)),h2,w2],axis=0);x=g.op('Reshape',[t,sh2])
    fea=C(x,'conv_first');nb=len({k.split('.')[1] for k in sd if k.startswith('body.')});cur=fea
    for b in range(nb):
        inp=cur
        for r_ in (1,2,3):
            p=f'body.{b}.rdb{r_}';feats=[cur]
            for c in range(1,6):
                xin=feats[0] if len(feats)==1 else g.op('Concat',feats,axis=1)
                y=C(xin,f'{p}.conv{c}')
                if c<5:feats.append(g.lrelu(y))
            cur=g.op('Add',[g.op('Mul',[y,g.const(np.array(0.2,np.float32))]),cur])
        cur=g.op('Add',[g.op('Mul',[cur,g.const(np.array(0.2,np.float32))]),inp])
    fea=g.op('Add',[fea,C(cur,'conv_body')])
    sc2=g.const(np.array([1,1,2,2],np.float32))
    fea=g.lrelu(C(g.op('Resize',[fea,'',sc2],mode='nearest'),'conv_up1'))
    fea=g.lrelu(C(g.op('Resize',[fea,'',sc2],mode='nearest'),'conv_up2'))
    out=C(g.lrelu(C(fea,'conv_hr')),'conv_last')
    if scale==2: # tamamlanan kenarı geri kes: çıktı tam 2×giriş
        e=g.op('Mul',[hw,two]);out=g.op('Slice',[out,g.const(np.array([0,0],np.int64)),e,g.const(np.array([2,3],np.int64))])
    g.save(out,path)
import os;os.makedirs('dist/models',exist_ok=True)
srvgg(load('models/realesr-general-x4v3.pth'),'dist/models/realesr-general-x4v3.onnx')
rrdb(load('models/RealESRGAN_x4plus_anime_6B.pth'),'dist/models/realesrgan-x4plus-anime6b.onnx',4)
rrdb(load('models/RealESRGAN_x4plus.pth'),'dist/models/realesrgan-x4plus.onnx',4)
rrdb(load('models/RealESRGAN_x2plus.pth'),'dist/models/realesrgan-x2plus.onnx',2)
for f in sorted(os.listdir('dist/models')):print(f,round(os.path.getsize('dist/models/'+f)/1e6,1),'MB')
