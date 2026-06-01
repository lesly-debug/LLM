import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.metrics import classification_report,confusion_matrix

df=pd.read_csv("StudentsPerformance.csv")
df["average"]=(df["math score"]+df["reading score"]+df["writing score"])/3
df["performance"]=np.where(df["average"]>=70,1,0)

X=df.drop(["math score","reading score","writing score","average","performance"],axis=1)
y=df["performance"]
encoders = {}

for col in X.columns:
    le=LabelEncoder()
    X[col]=le.fit_transform(X[col])
    encoders[col] = le

scaler=StandardScaler()
X=scaler.fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,random_state=42)


model=tf.keras.Sequential([tf.keras.layers.Dense(32,activation='relu',input_shape=(X_train.shape[1],)),tf.keras.layers.Dense(16,activation='relu'),tf.keras.layers.Dense(8,activation='relu'),tf.keras.layers.Dense(1,activation='sigmoid')])
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
history=model.fit(X_train,y_train,epochs=100,batch_size=16,validation_split=0.2,verbose=1)
loss, accuracy=model.evaluate(X_test,y_test,verbose=0)
print("\nAccuracy:",accuracy)

y_pred=model.predict(X_test)
y_pred=(y_pred>0.5).astype(int)

print("\nMatriz de Confusion")
print(confusion_matrix(y_test,y_pred))
print("\nReporte de Clasificacion")
print(classification_report(y_test,y_pred))
model.save("modelo_rendimiento_academico.h5")
print("\nModelo guardado correctamente.")