# -*- coding: utf-8 -*-
"""
Created on Sat Nov 30 10:21:12 2024

@author: FADEGNON Steeve
"""

import json

# Charger les annotations de MSCOCO
annotation_file = r"E:\Group5_ML\data\annotations\captions_train2017.json"
with open(annotation_file, 'r') as f:
    data = json.load(f)
# Construire un dictionnaire {nom_image: légende}
captions = {}
for annotation in data['annotations']:
    image_id = annotation['image_id']
    image_name = f"{str(image_id).zfill(12)}.jpg"
    caption = annotation['caption']
    captions[image_name] = caption
    
print(captions)

# Sauvegarder dans un nouveau fichier JSON
output_file = r"E:\Group5_ML\data\captionstrain.json"
with open(output_file, 'w') as f:
    json.dump(captions, f)N

