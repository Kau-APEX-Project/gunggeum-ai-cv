from pathlib import Path
import json, hashlib, tempfile, shutil
import numpy as np
import onnx
from PIL import Image
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process

def convert_weight_fp16(source: str | Path, destination: str | Path) -> list[str]:
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Source and destination must be different files.')
    model = onnx.load(str(source))
    casts, converted = [], []
    for initializer in model.graph.initializer:
        if initializer.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(initializer)
        if values.size < 64 or not np.isfinite(values).all():
            continue
        if np.abs(values).max() > 65504:
            continue
        name = initializer.name
        stored = name + '__stored_fp16'
        initializer.CopyFrom(numpy_helper.from_array(
            values.astype(np.float16), name=stored))
        casts.append(helper.make_node(
            'Cast', [stored], [name], to=TensorProto.FLOAT,
            name=name + '__restore_fp32'))
        converted.append(name)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(destination))
    return converted



def weight_int8(src,dst):
    model=onnx.load(str(src));initializers={t.name:t for t in model.graph.initializer};new_nodes=[];removed=set();extra=[]
    for node in model.graph.node:
     if node.op_type in ('Conv','Gemm') and node.input[1] in initializers:
      old=node.input[1];w=numpy_helper.to_array(initializers[old]);axis=0
      if node.op_type=='Gemm':
       attrs={x.name:helper.get_attribute_value(x) for x in node.attribute};axis=0 if attrs.get('transB',0) else 1
      reduction=tuple(i for i in range(w.ndim) if i!=axis)
      scale=np.maximum(np.max(np.abs(w),axis=reduction)/127,np.finfo(np.float32).tiny).astype(np.float32)
      shape=[1]*w.ndim;shape[axis]=len(scale)
      q=np.clip(np.rint(w/scale.reshape(shape)),-127,127).astype(np.int8)
      qn=old+'_int8';sn=old+'_scale';zn=old+'_zero';dn=old+'_dequant'
      extra.extend([numpy_helper.from_array(q,qn),numpy_helper.from_array(scale,sn),numpy_helper.from_array(np.zeros_like(scale,dtype=np.int8),zn)])
      new_nodes.append(helper.make_node('DequantizeLinear',[qn,sn,zn],[dn],axis=axis,name=old+'_weight_dequant'))
      node.input[1]=dn;
      removed.add(old)
     new_nodes.append(node)
    kept=[t for t in model.graph.initializer if t.name not in removed]
    del model.graph.initializer[:];model.graph.initializer.extend(kept+extra)
    del model.graph.node[:];model.graph.node.extend(new_nodes)
    onnx.save(model,str(dst))
    onnx.checker.check_model(str(dst));print('Quantization complete',dst.stat().st_size,flush=True)

def clear_descriptions(message):
    if 'doc_string' in message.DESCRIPTOR.fields_by_name:
        message.ClearField('doc_string')
    for field,value in message.ListFields():
        if field.type == field.TYPE_MESSAGE:
            if field.is_repeated:
                for item in value:
                    clear_descriptions(item)
            else:
                clear_descriptions(value)

def main():
    base=Path(__file__).resolve().parent
    out=base/'converted_models'
    out.mkdir(exist_ok=True)
    src=base/'models/exp_field_002_fp32.onnx'
    shutil.copy2(src,out/src.name)
    convert_weight_fp16(src,out/'exp_field_002_weightfp16.onnx')
    model=convert_float_to_float16(onnx.load(str(src)),keep_io_types=True)
    available={x.name for x in model.graph.input}|{x.name for x in model.graph.initializer}
    pending=list(model.graph.node);ordered=[]
    while pending:
        ready=[n for n in pending if all(not x or x in available for x in n.input)]
        if not ready: raise ValueError('Unresolved graph')
        for n in ready:
            ordered.append(n);available.update(n.output);pending.remove(n)
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    onnx.save(model,str(out/'exp_field_002_fp16.onnx'))
    weight_int8(src,out/'exp_field_002_weightint8.onnx')
    cal=json.loads((base/'calibration/manifest.json').read_text(encoding='utf-8'))['images']
    assert len(cal)==337
    for r in cal:
        assert hashlib.sha256((base/'calibration'/r['file']).read_bytes()).hexdigest()==r['sha256']
    class Reader(CalibrationDataReader):
        def __init__(self): self.it=iter(cal);self.n=0
        def get_next(self):
            r=next(self.it,None)
            if r is None:return None
            with Image.open(base/'calibration'/r['file']) as im:
                assert im.size==(320,320)
                a=np.asarray(im.convert('RGB'),dtype=np.float32)/255
            x=np.ascontiguousarray(((a-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)).transpose(2,0,1)[None])
            self.n+=1
            if self.n%60==0:print('Calibration',self.n,flush=True)
            return {'image':x}
    with tempfile.TemporaryDirectory() as tmp:
        pre=Path(tmp)/'preprocessed_fp32.onnx'
        quant_pre_process(str(src),str(pre),skip_optimization=True,skip_symbolic_shape=True)
        quantize_static(str(pre),str(out/'exp_field_002_int8.onnx'),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,calibrate_method=CalibrationMethod.MinMax,op_types_to_quantize=['Conv','Gemm','MatMul'],extra_options={'CalibMaxIntermediateOutputs':8})
    report={}
    for p in sorted(out.glob('*.onnx')):
        model = onnx.load(str(p))
        clear_descriptions(model)
        onnx.save(model,str(p))
        onnx.checker.check_model(str(p))
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        report[p.name]={'bytes':p.stat().st_size,'sha256':digest,'matches_supplied_model':digest==hashlib.sha256((base/'models'/p.name).read_bytes()).hexdigest() if (base/'models'/p.name).exists() else None}
    dest=base/'results/reconverted'
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'conversion.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    main()
