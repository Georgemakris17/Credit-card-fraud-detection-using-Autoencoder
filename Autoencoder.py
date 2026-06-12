#https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data
import pandas as pd 
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, MinMaxScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from datetime import datetime

df = pd.read_csv('creditcard.csv')

RANDOM_SEED = 42
TRAINING_SAMPLE = 200000
VALIDATE_SIZE = 0.2
RATIO_TO_FRAUD = 15
BATCH_SIZE = 256

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

df.columns = map(str.lower, df.columns)
df.rename(columns={'class': 'label'}, inplace=True)

df['log10_amount'] = np.log10(df.amount + 0.00001)

df = df.drop(['time', 'amount'], axis=1)

fraud = df[df.label == 1]
clean = df[df.label == 0]

clean_undersampled = clean.sample(int(len(fraud) * RATIO_TO_FRAUD), random_state=RANDOM_SEED)

visualisation_initial = pd.concat([fraud, clean_undersampled])

features, labels = visualisation_initial.drop('label', axis=1).values, visualisation_initial.label.values

clean = clean.sample(frac=1).reset_index(drop=True)

X_train = clean.iloc[:TRAINING_SAMPLE].drop('label', axis=1)
X_test = pd.concat([clean.iloc[TRAINING_SAMPLE:], fraud]).sample(frac=1)

X_train, X_validate = train_test_split(X_train, test_size=VALIDATE_SIZE, random_state=RANDOM_SEED)
X_test, y_test = X_test.drop('label', axis=1).values, X_test.label.values

pipeline = Pipeline([('normalizer', Normalizer()), ('scaler', MinMaxScaler())])
pipeline.fit(X_train)

X_train_transformed = pipeline.transform(X_train)
X_validate_transformed = pipeline.transform(X_validate)
X_test_transformed = pipeline.transform(X_test)

input_dim = X_train_transformed.shape[1]
autoencoder = tf.keras.models.Sequential([
    tf.keras.layers.Dense(input_dim, activation='elu', input_shape=(input_dim, )), 
    tf.keras.layers.Dense(16, activation='elu'),
    tf.keras.layers.Dense(8, activation='elu'),
    tf.keras.layers.Dense(4, activation='elu'),
    tf.keras.layers.Dense(2, activation='elu'),
    tf.keras.layers.Dense(4, activation='elu'),
    tf.keras.layers.Dense(8, activation='elu'),
    tf.keras.layers.Dense(16, activation='elu'),
    tf.keras.layers.Dense(input_dim, activation='elu')
])

autoencoder.compile(optimizer="adam", loss="mse", metrics=["mse", "accuracy"])

autoencoder.summary()

yyyymmddHHMM = datetime.now().strftime('%Y%m%d%H%M')

history = autoencoder.fit(X_train_transformed, X_train_transformed,shuffle=True,epochs=50,validation_data=(X_validate_transformed, X_validate_transformed))

reconstructions = autoencoder.predict(X_test_transformed)

mse = np.mean(np.power(X_test_transformed - reconstructions, 2), axis=1)

clean = mse[y_test==0]
fraud = mse[y_test==1]

plt.figure(figsize=(10, 6))
plt.hist(clean, bins=50, alpha=0.7, color='blue', label='Clean')
plt.hist(fraud, bins=50, alpha=0.7, color='red', label='Fraud')
plt.title('Distribution of Reconstruction Loss')
plt.xlabel('MSE (Reconstruction Loss)')
plt.ylabel('Frequency')
plt.legend(loc='upper right')
plt.savefig('reconstruction_loss_distribution.png')

plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='red')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('training_validation_loss.png')
