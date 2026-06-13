import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Cargar modelo
model = load_model("/Users/YazminC/Desktop/Materias_IPN/Qunto_Semestre/redes/tercer_parcial/proyecto/poner.h5")


#labels = {v: k for k, v in train_generator.class_indices.items()}
labels = {0: 'African Violet (Saintpaulia ionantha)', 1: 'Aloe Vera', 2: 'Anthurium (Anthurium andraeanum)', 3: 'Areca Palm (Dypsis lutescens)', 4: 'Asparagus Fern (Asparagus setaceus)', 5: 'Begonia (Begonia spp.)', 6: 'Bird of Paradise (Strelitzia reginae)', 7: 'Birds Nest Fern (Asplenium nidus)', 8: 'Boston Fern (Nephrolepis exaltata)', 9: 'Calathea', 10: 'Cast Iron Plant (Aspidistra elatior)', 11: 'Chinese Money Plant (Pilea peperomioides)', 12: 'Chinese evergreen (Aglaonema)', 13: 'Christmas Cactus (Schlumbergera bridgesii)', 14: 'Chrysanthemum', 15: 'Ctenanthe', 16: 'Daffodils (Narcissus spp.)', 17: 'Dracaena', 18: 'Dumb Cane (Dieffenbachia spp.)', 19: 'Elephant Ear (Alocasia spp.)', 20: 'English Ivy (Hedera helix)', 21: 'Hyacinth (Hyacinthus orientalis)', 22: 'Iron Cross begonia (Begonia masoniana)', 23: 'Jade plant (Crassula ovata)', 24: 'Kalanchoe', 25: 'Lilium (Hemerocallis)', 26: 'Lily of the valley (Convallaria majalis)', 27: 'Money Tree (Pachira aquatica)', 28: 'Monstera Deliciosa (Monstera deliciosa)', 29: 'Orchid', 30: 'Parlor Palm (Chamaedorea elegans)', 31: 'Peace lily', 32: 'Poinsettia (Euphorbia pulcherrima)', 33: 'Polka Dot Plant (Hypoestes phyllostachya)', 34: 'Ponytail Palm (Beaucarnea recurvata)', 35: 'Pothos (Ivy arum)', 36: 'Prayer Plant (Maranta leuconeura)', 37: 'Rattlesnake Plant (Calathea lancifolia)', 38: 'Rubber Plant (Ficus elastica)', 39: 'Sago Palm (Cycas revoluta)', 40: 'Schefflera', 41: 'Snake plant (Sanseviera)', 42: 'Tradescantia', 43: 'Tulip', 44: 'Venus Flytrap', 45: 'Yucca', 46: 'ZZ Plant (Zamioculcas zamiifolia)'}

# Imagen a probar
img_path = "plantas/WhatsApp Image 2025-12-02 at 19.46.25.jpeg"
img = cv2.imread(img_path)

# Conversión a RGB y preprocesamiento
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (224, 224))
img_norm = img_resized / 255.0
img_input = np.expand_dims(img_norm, axis=0)

# Predicción
pred = model.predict(img_input)
class_index = np.argmax(pred)
predicted_label = labels[class_index]

# Mostrar imagen y predicción
plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.axis("off")
plt.title(f"Posiblemente tu plantita es: {predicted_label}", fontsize=16)
plt.show()

print("Posiblemente tu plantita es:", predicted_label)


