"""Map the Google Big Vision image parameters to the SiglipVisionModel layout."""
import hashlib
import json
import zipfile

import numpy as np

VISION_MANIFEST_SHA256='f72922040d1e2dd2a113c5290c8b1bf7666055b45e75e15d4932a9b7c244ecf6'


def convert(path):
    with zipfile.ZipFile(path) as archive:
        entries=sorted((item.filename,item.file_size,item.CRC) for item in archive.infolist()
                       if item.filename.startswith('params/img/'))
    digest=hashlib.sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest()
    if len(entries)!=36 or digest!=VISION_MANIFEST_SHA256:
        raise ValueError('Unexpected Google Big Vision visual checkpoint manifest')
    output={}
    with np.load(path,allow_pickle=False) as archive:
        def array(name):
            return archive['params/img/'+name]

        def put(name,value):
            output['vision_model.'+name]=np.ascontiguousarray(value)

        def norm(source,target):
            put(target+'.weight',array(source+'/scale'))
            put(target+'.bias',array(source+'/bias'))

        put('embeddings.patch_embedding.weight',array('embedding/kernel').transpose(3,2,0,1))
        put('embeddings.patch_embedding.bias',array('embedding/bias'))
        put('embeddings.position_embedding.weight',array('pos_embedding')[0])
        norm('Transformer/encoder_norm','post_layernorm')
        norm('MAPHead_0/LayerNorm_0','head.layernorm')
        put('head.probe',array('MAPHead_0/probe'))
        block='Transformer/encoderblock/'
        for i in (0,1):
            scales=array(f'{block}LayerNorm_{i}/scale')
            biases=array(f'{block}LayerNorm_{i}/bias')
            for layer in range(27):
                put(f'encoder.layers.{layer}.layer_norm{i+1}.weight',scales[layer])
                put(f'encoder.layers.{layer}.layer_norm{i+1}.bias',biases[layer])
        for i in (0,1):
            dense=f'MlpBlock_0/Dense_{i}'
            put(f'head.mlp.fc{i+1}.weight',array(f'MAPHead_0/{dense}/kernel').T)
            put(f'head.mlp.fc{i+1}.bias',array(f'MAPHead_0/{dense}/bias'))
            weights=array(f'{block}{dense}/kernel')
            biases=array(f'{block}{dense}/bias')
            for layer in range(27):
                put(f'encoder.layers.{layer}.mlp.fc{i+1}.weight',weights[layer].T)
                put(f'encoder.layers.{layer}.mlp.fc{i+1}.bias',biases[layer])
        attention='MultiHeadDotProductAttention_0'
        for source,dest in [('query','q'),('key','k'),('value','v'),('out','out')]:
            kernel=array(f'{block}{attention}/{source}/kernel')
            bias=array(f'{block}{attention}/{source}/bias')
            for layer in range(27):
                prefix=f'encoder.layers.{layer}.self_attn.{dest}_proj'
                put(prefix+'.weight',kernel[layer].reshape(1152,1152).T)
                put(prefix+'.bias',bias[layer].reshape(1152))
        prefix=f'MAPHead_0/{attention}'
        qkv=['query','key','value']
        put('head.attention.in_proj_weight',np.concatenate([array(f'{prefix}/{p}/kernel').reshape(1152,1152).T for p in qkv]))
        put('head.attention.in_proj_bias',np.concatenate([array(f'{prefix}/{p}/bias').reshape(1152) for p in qkv]))
        put('head.attention.out_proj.weight',array(f'{prefix}/out/kernel').reshape(1152,1152).T)
        put('head.attention.out_proj.bias',array(f'{prefix}/out/bias'))
    assert len(output)==448
    return output
