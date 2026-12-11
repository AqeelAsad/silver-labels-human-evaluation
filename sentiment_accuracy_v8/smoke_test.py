#!/usr/bin/env python3
"""Fast GPU/Keras compatibility test for every v7 architecture."""
import importlib.util
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

spec=importlib.util.spec_from_file_location('train_neural',Path(__file__).with_name('train_neural.py'))
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
gpus=tf.config.list_physical_devices('GPU')
if not gpus: raise RuntimeError('No TensorFlow GPU detected')
for gpu in gpus:
    try: tf.config.experimental.set_memory_growth(gpu,True)
    except RuntimeError: pass
x=np.array([[2,3,4,0,0,0,0,0],[5,6,7,8,0,0,0,0],[9,10,0,0,0,0,0,0],[2,5,8,10,11,0,0,0]],dtype=np.int32)
y=np.array([0,1,2,1],dtype=np.int32)
for name in module.MODELS:
    keras.backend.clear_session(); tf.random.set_seed(42)
    model=module.model_factory(tf,keras,name,64,8,32,4,64,16,0.1)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy')
    loss=float(model.train_on_batch(x,y)); pred=model.predict(x,verbose=0)
    assert pred.shape==(4,3) and np.isfinite(pred).all() and np.isfinite(loss)
    print(f'{name}: OK params={model.count_params()} loss={loss:.6f}')
print('NEURAL V7 SMOKE TEST PASSED | GPU:',gpus)
