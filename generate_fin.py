import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoTokenizer
import torchvision.transforms as transforms
from torchvision import models
import matplotlib.pyplot as plt

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model_serialized_path = "image_captioning_model_fin.pth"

# Définition des classes du modèle (Idem à celle utilisée pendant l'entraînement)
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

# Charger le modèle sauvegardé
def load_model(model_serialized_path):
    checkpoint = torch.load(model_serialized_path)
    model = ImageCaptioningModel(
        embed_size=checkpoint['embed_size'],
        hidden_size=checkpoint['hidden_size'],
        vocab_size=checkpoint['vocab_size'],
        num_layers=checkpoint['num_layers']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

# Prétraitement des images
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)

# Génération de légendes
def generate_caption(image_path, model, tokenizer, max_length=50):
    image_tensor = preprocess_image(image_path)
    
    # Initialiser la légende avec le token de début (par exemple, [CLS] ou <start>)
    caption = [tokenizer.cls_token_id]  # [CLS] token de BERT comme token de début
    caption_tensor = torch.tensor(caption).unsqueeze(0).to(device)
    
    # Générer la légende
    for _ in range(max_length):
        outputs = model(image_tensor, caption_tensor)
        _, predicted = outputs.max(2)  # Prédire le mot suivant

        predicted_token = predicted[:, -1].item()  # Obtenir le dernier token
        caption_tensor = torch.cat((caption_tensor, predicted[:, -1].unsqueeze(1)), dim=1)

        # Si le token de fin est atteint (par exemple, <end> ou [SEP]), on arrête la génération
        if predicted_token == tokenizer.sep_token_id:
            break

    caption = tokenizer.decode(caption_tensor[0], skip_special_tokens=True)
    return caption

# Affichage de l'image avec la légende générée
def display_image_with_caption(image_path, caption):
    image = Image.open(image_path)
    plt.imshow(image)
    plt.axis('off')
    plt.title(caption)
    plt.show()

# Tester le modèle avec une image
def test_model(image_path):
    model = load_model(model_serialized_path)
    caption = generate_caption(image_path, model, tokenizer)
    display_image_with_caption(image_path, caption)

# Exemple d'utilisation
if __name__ == "__main__":
    image_path = r"C:\Users\FADEGNON Steeve\Group5_ML\data\images\val2017\000000577862.jpg"  # Remplacez par le chemin de l'image que vous voulez tester
    test_model(image_path)
