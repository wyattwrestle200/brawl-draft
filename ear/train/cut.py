import onnx,onnxsim,onnx.utils,sys
from onnx import helper,TensorProto as T
P='sherpa-onnx-nemo-ctc-en-conformer-small/model.int8.onnx'
TF=400
for L in (15,11,7):
    m=onnx.load(P);h=f'/layers.{L}/norm_out/Add_1_output_0';g=m.graph
    if L==15:
        g.output.append(helper.make_tensor_value_info(h,T.FLOAT,[1,TF//4,176]))
    else:
        while g.output:g.output.pop()
        g.output.append(helper.make_tensor_value_info(h,T.FLOAT,[1,TF//4,176]))
    g.node.append(helper.make_node('Identity',[h],['enc']))
    [g.output.remove(o) for o in list(g.output) if o.name==h];g.output.append(helper.make_tensor_value_info('enc',T.FLOAT,[1,TF//4,176]))
    inn=[i.name for i in g.input]
    s,ok=onnxsim.simplify(m,overwrite_input_shapes={inn[0]:[1,80,TF],inn[1]:[1]},skip_shape_inference=False)
    onnx.save(s,f'enc{L}.onnx');import os;print(L,ok,os.path.getsize(f'enc{L}.onnx')/1e6,[ (o.name) for o in s.graph.output])
