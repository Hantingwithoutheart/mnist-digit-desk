import sys
import tensorflow as tf

model = tf.keras.models.Sequential([ 

    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),


    tf.keras.layers.MaxPooling2D((2, 2)),


    tf.keras.layers.Flatten(),


    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),


    tf.keras.layers.Dense(10, activation='softmax')
    
])


if __name__ == "__main__":
    (x, y), (test, labels) = tf.keras.datasets.mnist.load_data()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    normalize = lambda a: a[..., None].astype("float32") / 255
    model.fit(normalize(x), y, epochs=10)
    model.evaluate(normalize(test), labels)
    model.save(sys.argv[1])
