## Project: Sentiment Analysis using Deep Learning (LSTM)
```
 project uses the IMDB Movie Reviews dataset, where textual data is converted into numerical form and learned using an Embedding + LSTM neural network.
 The model captures contextual meaning and long-term dependencies in text, making it well-suited for sentiment classification.
```
## Model Architecture
```
Embedding Layer to transform words into dense vector representations
LSTM (Long Short-Term Memory) to understand sequential and contextual patterns in reviews
Dropout to reduce overfitting
Sigmoid Output Layer for binary classification
```
## Key Features
```
Text preprocessing using padding and vocabulary limitation
Binary classification using Binary Cross-Entropy Loss
Model evaluation on unseen test data
Visualization of training vs validation accuracy
Real-time sentiment prediction on custom user reviews
Trained model saved for future deployment
```
## Tech Stack
```
Python
TensorFlow / Keras
NumPy
Matplotlib
Deep Learning (NLP)
```
## Results
```
The model achieved strong accuracy on test data and successfully predicts sentiment for new movie reviews.
```
