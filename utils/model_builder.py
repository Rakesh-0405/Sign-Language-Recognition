"""
The CNN described in the report (Chapter 4.2):

  Step 1  Convolution + ReLU   (feature detectors / feature maps)
  Step 2  Max pooling
  Step 3  Flattening
  Step 4  Full connection (dense layers) and a softmax output
"""
import config


def build_cnn(num_classes, image_size=None, learning_rate=None):
    from tensorflow import keras
    from tensorflow.keras import layers

    size = image_size or config.IMAGE_SIZE
    model = keras.Sequential(
        [
            layers.Input(shape=(size, size, 1)),
            layers.Rescaling(1.0 / 255),                              # pixels 0..255 -> 0..1

            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),   # convolution + ReLU
            layers.MaxPooling2D((2, 2)),                                    # pooling

            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),

            layers.Flatten(),                                         # flattening
            layers.Dense(128, activation="relu"),                     # full connection
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),          # class probabilities
        ],
        name="sign_language_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate or config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_augmenter():
    """Small random shifts/zoom/rotation used ONLY while training (not saved in the model)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential(
        [
            layers.RandomRotation(0.05, fill_mode="constant", fill_value=255.0),
            layers.RandomZoom(0.10, fill_mode="constant", fill_value=255.0),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=255.0),
        ],
        name="augmentation",
    )
