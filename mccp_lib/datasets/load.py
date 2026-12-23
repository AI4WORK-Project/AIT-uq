# TODO: merge with loader.py
from mccp_lib.utils.proc_data import train_test_split

import keras
from keras.datasets import mnist, fashion_mnist, cifar10, cifar100, boston_housing
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
from typing import Union, List, Tuple, Optional, Any


def load_cifar10() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
  (x_train, y_train), (x_test, y_test) = cifar10.load_data()
  x_train = x_train.reshape(x_train.shape[0], 32, 32, 3)
  x_test = x_test.reshape(x_test.shape[0], 32, 32, 3)
  y_train = keras.utils.to_categorical(y_train, 10)
  y_test = keras.utils.to_categorical(y_test, 10)
  input_shape = (32, 32, 3)
  x_train = x_train.astype('float32')
  x_test = x_test.astype('float32')
  x_train /= 255
  x_test /= 255
  return x_train, y_train, x_test, y_test, input_shape


def load_cifar100() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
  (x_train, y_train), (x_test, y_test) = cifar100.load_data(label_mode="fine")
  x_train = x_train.reshape(x_train.shape[0], 32, 32, 3)
  x_test = x_test.reshape(x_test.shape[0], 32, 32, 3)
  y_train = keras.utils.to_categorical(y_train, 100)
  y_test = keras.utils.to_categorical(y_test, 100)
  input_shape = (32, 32, 3)
  x_train = x_train.astype('float32')
  x_test = x_test.astype('float32')
  x_train /= 255
  x_test /= 255
  return x_train, y_train, x_test, y_test, input_shape


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
  (x_train, y_train), (x_test, y_test) = mnist.load_data()
  x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
  x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
  y_train = keras.utils.to_categorical(y_train, 10)
  y_test = keras.utils.to_categorical(y_test, 10)
  input_shape = (28, 28, 1)
  x_train = x_train.astype('float32')
  x_test = x_test.astype('float32')
  x_train /= 255
  x_test /= 255
  return x_train, y_train, x_test, y_test, input_shape


def load_fashion_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
  (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
  x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
  x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
  y_train = keras.utils.to_categorical(y_train, 10)
  y_test = keras.utils.to_categorical(y_test, 10)
  input_shape = (28, 28, 1)
  x_train = x_train.astype('float32')
  x_test = x_test.astype('float32')
  x_train /= 255
  x_test /= 255
  return x_train, y_train, x_test, y_test, input_shape


# def load_tiny_imagenet():
#   dataset = load_dataset("zh-plus/tiny-imagenet")
#   train = dataset['train']
#   x_train = [x['image'] for x in train]
#   x_train = [img_to_array(x) for x in x_train]
#   y_train = [x['label'] for x in train]
#   test = dataset['valid']
#   x_test = [x['image'] for x in test]
#   x_test = [img_to_array(x) for x in x_test]
#   y_test = [x['label'] for x in test]

#   culledx_train = [ind for ind, x in enumerate(x_train) if x.shape != (64, 64, 3)]
#   x_train = [x for x in x_train if x.shape == (64, 64, 3)]
#   for index in sorted(culledx_train, reverse=True):
#     del y_train[index]

#   culledx_test = [ind for ind, x in enumerate(x_test) if x.shape != (64, 64, 3)]
#   x_test = [x for x in x_test if x.shape == (64, 64, 3)]
#   for index in sorted(culledx_test, reverse=True):
#     del y_test[index]

#   x_train, x_test = np.asarray(x_train), np.asarray(x_test)
#   y_train, y_test = np.asarray(y_train), np.asarray(y_test)
#   x_train = x_train.reshape(x_train.shape[0], 64, 64, 3)
#   x_test = x_test.reshape(x_test.shape[0], 64, 64, 3)
#   y_train = keras.utils.to_categorical(y_train, 200)
#   y_test = keras.utils.to_categorical(y_test, 200)
#   input_shape = (64, 64, 3)
#   x_train = x_train.astype('float32')
#   x_test = x_test.astype('float32')
#   x_train /= 255
#   x_test /= 255

#   return x_train, y_train, x_test, y_test, input_shape


def load_housing_prices() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
  (x_train, y_train), (x_test, y_test) = boston_housing.load_data(path="boston_housing.npz", test_split=0.2, seed=64)
  input_shape = x_train.shape[1]
  x_train = np.asarray(x_train)
  y_train = np.asarray(y_train)
  x_test = np.asarray(x_test)
  y_test = np.asarray(y_test)
  n_train = x_train.shape[0]
  in_shape = x_train.shape[1]

  idx = np.random.permutation(n_train)
  n_half = int(np.floor(n_train/2))
  idx_train, idx_cal = idx[:n_half], idx[n_half:2*n_half]

  scalerX = StandardScaler()
  scalerX = scalerX.fit(x_train[idx_train])

  x_train = scalerX.transform(x_train)
  x_test = scalerX.transform(x_test)

  mean_y_train = np.mean(np.abs(y_train[idx_train]))
  y_train = np.squeeze(y_train)/mean_y_train
  y_test = np.squeeze(y_test)/mean_y_train

  return x_train, y_train, x_test, y_test, idx_train, idx_cal, input_shape


# def load_blog_feedback():
#   dataset = load_dataset("wwydmanski/blog-feedback")
#   train = pd.DataFrame(data=dataset['train'])
#   test = pd.DataFrame(data=dataset['test'])

#   y_train = train['target']
#   del train['target']
#   y_test = test['target']
#   del test['target']

#   x_train = np.asarray(train)
#   y_train = np.asarray(y_train)
#   x_test = np.asarray(test)
#   y_test = np.asarray(y_test)
#   input_shape = x_train.shape[1]

#   n_train = x_train.shape[0]
#   idx = np.random.permutation(n_train)
#   n_half = int(np.floor(n_train/2))
#   idx_train, idx_cal = idx[:n_half], idx[n_half:2*n_half]

#   scaler = StandardScaler()
#   scaler.fit(x_train[idx_train])

#   x_train = scaler.transform(x_train)
#   x_test = scaler.transform(x_test)

#   mean_y_train = np.mean(np.abs(y_train[idx_train]))
#   y_train = np.squeeze(y_train)/mean_y_train
#   y_test = np.squeeze(y_test)/mean_y_train

#   return x_train, x_test, y_train, y_test, input_shape


def load_concrete(path_to_dataset: str = '/home/alexiatoumpa/data/concrete_dataset/concrete_data.csv') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
  column_names = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer", "Coarse Aggregate",
                  "Fine Aggregate", "Age", "Concrete compressive strength"]
  data = pd.read_csv(path_to_dataset, skiprows=1, names=column_names)
  # data.drop(index = data.index[0], axis=0, inplace=True)

  y = data['Concrete compressive strength'].values.astype(float)
  del data['Concrete compressive strength']
  # x = data.astype(float)
  x = data.values.astype(float)
  x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

  # x_train = np.asarray(x_train)
  # y_train = np.asarray(y_train)
  # x_test = np.asarray(x_test)
  # y_test = np.asarray(y_test)
  input_shape = x_train.shape[1]

  n_train = x_train.shape[0]
  idx = np.random.permutation(n_train)
  n_half = int(np.floor(n_train/2))
  idx_train, idx_cal = idx[:n_half], idx[n_half:2*n_half]

  scaler = StandardScaler()
  scaler.fit(x_train[idx_train])

  x_train = scaler.transform(x_train)
  x_test = scaler.transform(x_test)

  mean_y_train = np.mean(np.abs(y_train[idx_train]))
  y_train = np.squeeze(y_train)/mean_y_train
  y_test = np.squeeze(y_test)/mean_y_train

  return x_train, x_test, y_train, y_test, input_shape


def load_abalone(path_to_dataset: str = '/home/alexiatoumpa/data/abalone_dataset/abalone_data.csv') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
  # load data
  column_names = ["sex", "length", "diameter", "height", "whole weight",
                "shucked weight", "viscera weight", "shell weight", "rings"]
  data = pd.read_csv(path_to_dataset, skiprows=1, names=column_names)

  # change string to boolean
  for label in "MFI":
    data[label] = data["sex"] == label
  del data["sex"]

  y = data.rings.values.astype(float)
  del data['rings']
  x = data.values.astype(float)

  x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
  # x_train = np.asarray(x_train)
  # y_train = np.asarray(y_train)
  # x_test = np.asarray(x_test)
  # y_test = np.asarray(y_test)
  input_shape = x_train.shape[1]

  n_train = x_train.shape[0]
  idx = np.random.permutation(n_train)
  n_half = int(np.floor(n_train/2))
  idx_train, idx_cal = idx[:n_half], idx[n_half:2*n_half]

  scaler = StandardScaler()
  scaler.fit(x_train[idx_train])

  x_train = scaler.transform(x_train)
  x_test = scaler.transform(x_test)

  mean_y_train = np.mean(np.abs(y_train[idx_train]))
  y_train = np.squeeze(y_train)/mean_y_train
  y_test = np.squeeze(y_test)/mean_y_train

  return x_train, x_test, y_train, y_test, input_shape


def load_custom_dataset() -> Tuple[int, int, int, int, int]:
  #TBD
  x_train, x_test, y_train, y_test, input_shape = 0,0,0,0,0
  return x_train, x_test, y_train, y_test, input_shape