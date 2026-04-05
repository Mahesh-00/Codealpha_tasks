import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, LSTM, TimeDistributed, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import seaborn as sns
import urllib.request
import zipfile
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class EmotionRecognition:
    def __init__(self, dataset_path=None):
        self.dataset_path = dataset_path or 'RAVDESS'
        self.emotions = {
            '01': 'neutral',
            '02': 'calm',
            '03': 'happy',
            '04': 'sad',
            '05': 'angry',
            '06': 'fearful',
            '07': 'disgust',
            '08': 'surprised'
        }
        self.model = None
        self.label_encoder = LabelEncoder()

    def download_ravdess(self):
        """Download RAVDESS dataset if not present"""
        if not os.path.exists(self.dataset_path):
            print("Downloading RAVDESS dataset...")
            url = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
            zip_path = "ravdess.zip"

            try:
                urllib.request.urlretrieve(url, zip_path)
                print("Extracting dataset...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(self.dataset_path)
                os.remove(zip_path)
                print("Dataset downloaded and extracted successfully!")
            except Exception as e:
                print(f"Error downloading dataset: {e}")
                print("Please download RAVDESS manually from: https://zenodo.org/record/1188976")
                return False
        return True

    def extract_features(self, file_path, mfcc=True, chroma=False, mel=False, n_mfcc=40, max_len=200):
        """Extract audio features from a file"""
        try:
            audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')

            # Extract MFCCs with time dimension preserved
            if mfcc:
                mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
                # Pad or truncate to fixed length
                if mfccs.shape[1] < max_len:
                    mfccs = np.pad(mfccs, ((0, 0), (0, max_len - mfccs.shape[1])), mode='constant')
                else:
                    mfccs = mfccs[:, :max_len]
                return mfccs.T  # Transpose to (time_steps, n_mfcc) for LSTM input
            else:
                return None

        except Exception as e:
            print(f"Error extracting features from {file_path}: {e}")
            return None

    def load_data(self):
        """Load and preprocess the dataset"""
        print("Loading dataset...")

        if not os.path.exists(self.dataset_path):
            if not self.download_ravdess():
                return None, None

        features = []
        labels = []

        # RAVDESS file naming: modality-vocal_channel-emotion-emotional_intensity-statement-repetition-actor.wav
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.wav'):
                    file_path = os.path.join(root, file)
                    parts = file.split('-')
                    if len(parts) >= 3:
                        emotion_code = parts[2]
                        if emotion_code in self.emotions:
                            emotion = self.emotions[emotion_code]
                            feature = self.extract_features(file_path)
                            if feature is not None:
                                features.append(feature)
                                labels.append(emotion)

        if not features:
            print("No audio files found. Please check the dataset path.")
            return None, None

        features = np.array(features)
        labels = np.array(labels)

        print(f"Loaded {len(features)} audio samples")
        print(f"Feature shape: {features.shape}")
        print(f"Unique emotions: {np.unique(labels)}")

        return features, labels

    def preprocess_data(self, features, labels):
        """Preprocess the data for training"""
        # Filter out None features
        valid_indices = [i for i, f in enumerate(features) if f is not None]
        features = [features[i] for i in valid_indices]
        labels = labels[valid_indices]

        if not features:
            print("No valid features found.")
            return None, None, None, None

        features = np.array(features)
        labels = np.array(labels)

        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(labels)
        labels_categorical = to_categorical(labels_encoded)

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels_categorical, test_size=0.2, random_state=42, stratify=labels_encoded
        )

        # Add channel dimension for CNN: (samples, time_steps, features, channels)
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2], 1)

        print(f"Training data shape: {X_train.shape}")
        print(f"Testing data shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def build_model(self, input_shape, num_classes):
        """Build CNN-LSTM model for emotion recognition"""
        model = Sequential()

        # CNN layers for feature extraction
        # Input shape: (time_steps, n_mfcc, channels)
        model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        # Reshape for LSTM - flatten spatial dimensions and keep time dimension
        # After CNN layers, shape is (time_steps', features', channels')
        model.add(TimeDistributed(Flatten()))

        # LSTM layers for sequence modeling
        model.add(LSTM(128, return_sequences=True))
        model.add(Dropout(0.3))

        model.add(LSTM(64))
        model.add(Dropout(0.3))

        # Dense layers for classification
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.3))

        model.add(Dense(num_classes, activation='softmax'))

        # Compile the model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def train_model(self, X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
        """Train the model"""
        if self.model is None:
            print("Model not built. Please build the model first.")
            return

        # Callbacks
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        model_checkpoint = ModelCheckpoint('best_emotion_model.h5', save_best_only=True, monitor='val_accuracy')

        # Train the model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, model_checkpoint],
            verbose=1
        )

        return history

    def evaluate_model(self, X_test, y_test):
        """Evaluate the model performance"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return

        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)

        # Classification report
        target_names = self.label_encoder.classes_
        print("\nClassification Report:")
        print(classification_report(y_true_classes, y_pred_classes, target_names=target_names))

        # Confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names, yticklabels=target_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.show()

    def predict_emotion(self, audio_file):
        """Predict emotion from a single audio file"""
        if self.model is None:
            print("Model not loaded. Please load a trained model.")
            return None

        features = self.extract_features(audio_file)
        if features is None:
            return None

        # Add batch and channel dimensions
        features = features.reshape(1, features.shape[0], features.shape[1], 1)
        prediction = self.model.predict(features)
        predicted_class = np.argmax(prediction, axis=1)
        emotion = self.label_encoder.inverse_transform(predicted_class)[0]

        return emotion

    def plot_training_history(self, history):
        """Plot training history"""
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.tight_layout()
        plt.show()

def main():
    """Main function to run the emotion recognition system"""
    print("Emotion Recognition from Speech")
    print("=" * 40)

    # Initialize the emotion recognition system
    er = EmotionRecognition()

    # Load and preprocess data
    features, labels = er.load_data()
    if features is None:
        return

    X_train, X_test, y_train, y_test = er.preprocess_data(features, labels)

    # Build the model
    input_shape = (X_train.shape[1], X_train.shape[2], 1)
    num_classes = y_train.shape[1]
    model = er.build_model(input_shape, num_classes)

    print("\nModel Summary:")
    model.summary()

    # Train the model
    print("\nTraining the model...")
    history = er.train_model(X_train, y_train, X_test, y_test, epochs=50)

    # Plot training history
    er.plot_training_history(history)

    # Evaluate the model
    print("\nEvaluating the model...")
    er.evaluate_model(X_test, y_test)

    print("\nEmotion Recognition System completed!")

if __name__ == "__main__":
    main()
