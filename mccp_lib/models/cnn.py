import keras
from keras.models import Model
from typing import Union, List, Tuple, Optional, Any


def dropout_layer(input: Any, percent: float, montecarlo: bool = True) -> Any:
    if montecarlo:
        return keras.layers.Dropout(percent)(input, training=True)
    else:
        return keras.layers.Dropout(percent)(input)


def build_cnn(montecarlo: bool = True, 
             activation: str = 'relu', 
             input_shape: Optional[Tuple[int, ...]] = None, 
             output_dims: Optional[int] = None) -> Model:
    input_layer = keras.layers.Input(input_shape)
    layer1A = keras.layers.Conv2D(32, (3, 3), activation=activation)(input_layer)
    pooling1 = keras.layers.MaxPooling2D((2, 2))(layer1A)
    dropout1 = dropout_layer(pooling1, 0.5, montecarlo)

    layer1B = keras.layers.Conv2D(64, (3, 3), activation=activation)(dropout1)
    pooling2 = keras.layers.MaxPooling2D((2, 2))(layer1B)
    dropout2 = dropout_layer(pooling2, 0.5, montecarlo)

    flatten_layer = keras.layers.Flatten()(dropout2)
    dense1 = keras.layers.Dense(128, activation=activation)(flatten_layer)
    output_layer = keras.layers.Dense(output_dims, activation='softmax')(dense1)

    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(loss=keras.losses.categorical_crossentropy,
                  optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
                  metrics=['accuracy'])
    return model


def train_cnn_model(x_train: Any, 
                   y_train: Any, 
                   input_shape: Optional[Tuple[int, ...]] = None, 
                   output_dims: Optional[int] = None, 
                   batch_size: int = 128, 
                   epochs: int = 10, 
                   verbose: int = 1) -> Model:
    model = build_cnn(montecarlo=True, activation='relu', input_shape=input_shape, 
                      output_dims=output_dims)
    history = model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, 
                        verbose=verbose)
    return model