import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers.legacy import Adam #
from tensorflow.keras.layers import Dropout
from tensorflow.keras.callbacks import CSVLogger, ReduceLROnPlateau, ModelCheckpoint

# Preprocesamiento de datos
train_dir = '/Users/YazminC/Desktop/Materias_IPN/Qunto_Semestre/redes/tercer_parcial/proyecto/train_processed'
val_dir = '/Users/YazminC/Desktop/Materias_IPN/Qunto_Semestre/redes/tercer_parcial/proyecto/validation_processed'
#aumento de datos de prueba limpio normalización de pixeles
train_datagen = ImageDataGenerator(rescpythoale=1./255, horizontal_flip=True,
zoom_range=0.2)
#normalizamos los datos de validación
val_datagen = ImageDataGenerator(rescale=1./255)

#Generadores para las imágenes 
train_generator = train_datagen.flow_from_directory(train_dir, target_size=(224,
224), batch_size=32, class_mode='categorical')

val_generator = val_datagen.flow_from_directory(val_dir, target_size=(224, 224),
batch_size=32, class_mode='categorical')


#_----------------Modelo---------------------------
#cargamos el modelo entrenado y quutamos la última capa 
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
# Congelar las capas base
base_model.trainable = False

#anadimos nuestras propias capas
x = base_model.output
x = GlobalAveragePooling2D()(x) #Pooling
x = Dropout(0.3)(x) #Regularización
x = Dense(128, activation='relu')(x) # Fully Connected
x = Dropout(0.3)(x) #Para evitar memorizar
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

#unimos movilenet y nuestro modelo
model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

#------------- Configuración de herramientas------------------------------
csv_logger = CSVLogger("training_csv", append=False) #guardamos los accuracy en un csv

lr_reducer = ReduceLROnPlateau( # Reducimos el LR si el error se estanca
    monitor="val_loss",
    factor=0.2,
    patience=5,
    min_lr=1e-6
)

checkpoint = ModelCheckpoint( #Vamos gurardando el mejor modelo por si se estanca el entrenamiento
    "poner.h5",
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False
)

callbacks_list = [csv_logger, lr_reducer, checkpoint]

#entrenamos la cabeza
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    steps_per_epoch=len(train_generator),
    validation_steps=len(val_generator),
    verbose=1,
    callbacks=callbacks_list
)

#  Fine-Turing
base_model.trainable = True
fine_tune_at = 40 # Descongelamos poquitas pq el dataset es pequeño

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

#bajamos el LR Y hacemos la compilación
model.compile(optimizer=Adam(learning_rate=1e-5),
loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

#hacemos el fine-turing
history_fine = model.fit(train_generator, validation_data=val_generator,
epochs=20, steps_per_epoch=len(train_generator),
validation_steps=len(val_generator),callbacks=callbacks_list
)

#imprimimos los resultados
import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.legend()
plt.show()

