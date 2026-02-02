import tensorflow as tf 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Conv2D,Flatten,Dropout,MaxPooling2D,Embedding,LSTM
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Load Data
vocab_size=10000
max_len=200 


(x_train,y_train),(x_test,y_test)=tf.keras.datasets.imdb.load_data(num_words=vocab_size)

# Pad Sequences

x_train=pad_sequences(x_train,maxlen=max_len)
x_test=pad_sequences(x_test,maxlen=max_len)

# Build Model Embedding+LSTM

model=Sequential([
    Embedding(input_dim=vocab_size,output_dim=128,input_length=max_len),

    LSTM(128,return_sequences=False),
    Dropout(0.5),

    Dense(1,activation='sigmoid')


])

#Compile Model
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

# Train Model

history=model.fit(x_train,y_train,epochs=5,batch_size=64,validation_data=(x_test,y_test))
# Evaluate Mode
test_loss,test_acc=model.evaluate(x_test,y_test)
print('Test Accuracy',test_acc)


# Plotting
plt.plot(history.history['accuracy'] , label='Train Accuracy')
plt.plot(history.history['val_accuracy'] , label='Validation Accuracy')
plt.legend()
plt.show()

# Predictions
word_index=tf.keras.datasets.imdb.get_word_index()

def encode_review(text):
    encoded=[]
    for word in text.lower().split():
        encoded.append(word_index.get(word,2))
    return pad_sequences([encoded],maxlen=max_len)
review='This Movie Was absolutely Amazing and Inspiring'
encode_review=encode_review(review)

prediction=model.predict(encode_review)

if prediction[0][0]>0.5:
    print('Positive Sentiment')
else:
    print('Negative Sentiment')

model.save('Sentiment_Analysis')