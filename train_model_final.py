# -*- coding: utf-8 -*-
"""
Entraînement et sauvegarde du modèle d'Image Captioning.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import json
from transformers import AutoTokenizer

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size
model_serialized_path = "image_captioning_model_fin.pth"

# **1. Définition des classes du modèle**
class CNNEncoder(nn.Module):
    def __init__(self, embed_size):
        super(CNNEncoder, self).__init__()
        resnet = models.resnet50(pretrained=True)
        for param in resnet.parameters():
            param.requires_grad = False
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(resnet.fc.in_features, embed_size)
        self.relu = nn.ReLU()

    def forward(self, images):
        features = self.resnet(images)
        features = features.view(features.size(0), -1)
        return self.relu(self.fc(features))

class RNNDecoder(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(RNNDecoder, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)
        inputs = torch.cat((features.unsqueeze(1), embeddings), dim=1)
        hiddens, _ = self.lstm(inputs)
        return self.fc(hiddens[:, 1:])

class ImageCaptioningModel(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(ImageCaptioningModel, self).__init__()
        self.encoder = CNNEncoder(embed_size)
        self.decoder = RNNDecoder(embed_size, hidden_size, vocab_size, num_layers)

    def forward(self, images, captions):
        features = self.encoder(images)
        return self.decoder(features, captions)

# **2. Classe pour le dataset**
class CaptionDataset(Dataset):
    def __init__(self, image_folder, caption_file, transform, tokenizer, max_length=50):
        with open(caption_file, 'r') as f:
            self.captions = json.load(f)
        self.image_folder = image_folder
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.images = list(self.captions.keys())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = f"{self.image_folder}/{self.images[idx]}"
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        caption = self.captions[self.images[idx]]
        tokens = self.tokenizer.encode(caption, max_length=self.max_length, padding='max_length', truncation=True)
        return image, torch.tensor(tokens), caption  # Ajout de la légende originale

# **3. Entraînement du modèle**
def train_and_save_model():
    image_folder = r"E:\Group5_ML\data\images\train2017"
    caption_file = r"E:\Group5_ML\data\captions.json"
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = CaptionDataset(image_folder, caption_file, transform, tokenizer)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    embed_size = 512
    hidden_size = 1024
    num_layers = 1
    learning_rate = 0.001
    num_epochs = 5

    model = ImageCaptioningModel(embed_size, hidden_size, vocab_size, num_layers).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in range(num_epochs):
        for i, (images, captions, _) in enumerate(dataloader):  # Légendes ignorées ici
            images, captions = images.to(device), captions.to(device)
            outputs = model(images, captions[:, :-1])
            loss = criterion(outputs.reshape(-1, vocab_size), captions[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}], Loss: {loss.item():.4f}")

    # Sauvegarde du modèle
    torch.save({
        'model_state_dict': model.state_dict(),
        'embed_size': embed_size,
        'hidden_size': hidden_size,
        'vocab_size': vocab_size,
        'num_layers': num_layers
    }, model_serialized_path)

# Entraînement et sauvegarde
if __name__ == "__main__":
    train_and_save_model()
