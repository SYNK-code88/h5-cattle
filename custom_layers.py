# custom_layers.py
import tensorflow as tf
from tensorflow.keras.layers import Layer

class Stack(Layer):
    def __init__(self, **kwargs):
        super(Stack, self).__init__(**kwargs)

    def call(self, inputs):
        return tf.stack(inputs, axis=1)

    def get_config(self):
        config = super(Stack, self).get_config()
        return config

class GetItem(Layer):
    def __init__(self, index, **kwargs):
        super(GetItem, self).__init__(**kwargs)
        self.index = index

    def call(self, inputs):
        return inputs[self.index]

    def get_config(self):
        config = super(GetItem, self).get_config()
        config.update({"index": self.index})
        return config

# Add more custom layers here as needed

# Dictionary of all custom objects
CUSTOM_OBJECTS = {
    "Stack": Stack,
    "GetItem": GetItem,
    # add more custom layers here
}
