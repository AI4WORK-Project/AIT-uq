import tensorflow as tf
import keras
import numpy as np
from typing import Union, List, Tuple, Optional, Any


class MultiQuantileLoss(tf.keras.losses.Loss):
    def __init__(self, quantiles: List[float], **kwargs: Any) -> None:
        super(MultiQuantileLoss, self).__init__(**kwargs)

        self.quantiles = quantiles

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:

        # get quantile value
        q_id = int(y_pred.name.split("/")[1][1:])
        q = self.quantiles[q_id]

        # minimize quantile error
        q_error = tf.subtract(y_true, y_pred)
        q_loss = tf.reduce_mean(tf.maximum(q*q_error, (q-1)*q_error), axis=-1)
        return q_loss
    

def build_mqnn(quantiles: List[float], 
              training_x_values: np.ndarray, 
              internal_nodes: List[int] = [32, 32], 
              montecarlo: bool = False,
              model_name: str = "mqnn", 
              optimizer: Optional[Any] = None, 
              input_normalization: bool = True) -> tf.keras.models.Model:

    input_dim = training_x_values.shape[1]
    output_dim = len(quantiles)

    # define normalizer
    # normalizer = tf.keras.layers.Normalization() ## commented this
    normalizer = tf.keras.layers.BatchNormalization() # added
    # normalizer.adapt(training_x_values) ## commented this

    # build model's node structure
    inputs = keras.layers.Input(shape=input_dim)
    mdl = normalizer(inputs)
    for i, n_nodes in enumerate(internal_nodes):
        mdl = keras.layers.Dense(n_nodes, activation='relu')(mdl)
        if i != (len(internal_nodes) - 1):
          mdl = keras.layers.Dropout(0.1)(mdl, training=montecarlo)
    outputs = [keras.layers.Dense(1, activation='linear', name="q%d" % q_i)(mdl) for q_i in range(output_dim)]
    del input_dim, output_dim, mdl, normalizer

    # define optimizer and loss functions
    optm_func = tf.optimizers.Adam(learning_rate=0.001) if optimizer is None else optimizer
    loss_func = MultiQuantileLoss(quantiles=quantiles)

    # build and compile model
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs, name=model_name)
    model.compile(optimizer=optm_func, loss=loss_func, metrics=['mae'])

    return model


def train_mqnn_model(x_train: np.ndarray, 
                    y_train: np.ndarray, 
                    quantiles: Optional[List[float]] = None, 
                    internal_nodes: List[int] = [128, 128], 
                    montecarlo: bool = True, 
                    epochs: int = 100, 
                    batch_size: int = 32, 
                    verbose: int = 1) -> tf.keras.models.Model:
    model = build_mqnn(quantiles, x_train, internal_nodes=internal_nodes, montecarlo=montecarlo)
    
    history = model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, 
                        verbose=verbose)
    return model

