import os
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from transformers import AutoTokenizer, MarianTokenizer, MarianMTModel
import torchvision.transforms as transforms
from torchvision import models
import pyttsx3
import tkinter as tk
from tkinter import filedialog, messagebox

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model_serialized_path = "image_captioning_model_fin.pth"
history = []

# Configuration de traduction
translation_model_name = "Helsinki-NLP/opus-mt-en-fr"
translation_model = MarianMTModel.from_pretrained(translation_model_name).to(device)
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)

# TTS (Text-to-Speech) Engine
tts_engine = pyttsx3.init()

# Modèles et Prétraitement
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


def load_model():
    checkpoint = torch.load(model_serialized_path, map_location=device)
    model = ImageCaptioningModel(
        embed_size=checkpoint['embed_size'],
        hidden_size=checkpoint['hidden_size'],
        vocab_size=checkpoint['vocab_size'],
        num_layers=checkpoint['num_layers']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)


def generate_caption(image_path, model, tokenizer, language="en", max_length=50):
    image_tensor = preprocess_image(image_path)
    caption = [tokenizer.cls_token_id]
    caption_tensor = torch.tensor(caption).unsqueeze(0).to(device)

    for _ in range(max_length):
        outputs = model(image_tensor, caption_tensor)
        _, predicted = outputs.max(2)
        predicted_token = predicted[:, -1].item()
        caption_tensor = torch.cat((caption_tensor, predicted[:, -1].unsqueeze(1)), dim=1)
        if predicted_token == tokenizer.sep_token_id:
            break

    caption_text = tokenizer.decode(caption_tensor[0], skip_special_tokens=True)
    if language == "fr":
        caption_text = translate_to_french(caption_text)
    return caption_text


def translate_to_french(text):
    inputs = translation_tokenizer.encode(text, return_tensors="pt").to(device)
    outputs = translation_model.generate(inputs, max_length=50, num_beams=5, early_stopping=True)
    return translation_tokenizer.decode(outputs[0], skip_special_tokens=True)


def add_to_history(image_path, caption):
    history.append((image_path, caption))


def play_caption(caption):
    tts_engine.say(caption)
    tts_engine.runAndWait()


# Interface Utilisateur
def clear_main_frame():
    for widget in main_frame.winfo_children():
        widget.destroy()


def show_home():
    clear_main_frame()
    home_label = tk.Label(
        main_frame,
        text="Bienvenue dans l'application de sous-titrage d'image.\n\n"
             "Fonctionnalités principales :\n"
             "- Génération de sous-titres pour des images.\n"
             "- Traduction automatique en Français ou Anglais.\n"
             "- Lecture audio des sous-titres générés.\n\n"
             "Cliquez sur 'Choisir une image' pour commencer.",
        bg="#ecf0f1",
        font=("Arial", 12),
        justify="center",
        wraplength=600,
    )
    home_label.pack(expand=True)


def choose_image():
    clear_main_frame()
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    if not file_path:
        return

    # Charger et redimensionner l'image sélectionnée
    selected_image = Image.open(file_path).resize((300, 300))
    img_tk = ImageTk.PhotoImage(selected_image)
    img_label = tk.Label(main_frame, image=img_tk, bg="#ecf0f1")
    img_label.image = img_tk
    img_label.grid(row=0, column=0, padx=20, pady=20, sticky="nw")

    # Ajouter les boutons et options à droite de l'image
    button_frame = tk.Frame(main_frame, bg="#ecf0f1")
    button_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nw")

    language_var = tk.StringVar(value="en")
    language_label = tk.Label(button_frame, text="Langue :", bg="#ecf0f1", font=("Arial", 12))
    language_label.pack(anchor="w", pady=5)
    tk.Radiobutton(button_frame, text="Français", variable=language_var, value="fr", bg="#ecf0f1").pack(anchor="w")
    tk.Radiobutton(button_frame, text="Anglais", variable=language_var, value="en", bg="#ecf0f1").pack(anchor="w")

    # Sous-titre généré en bas de l'image
    caption_frame = tk.Frame(main_frame, bg="#ecf0f1", bd=2, relief="solid", padx=10, pady=10)
    caption_frame.grid(row=1, column=0, columnspan=2, pady=20, sticky="n")
    
    caption_label = tk.Label(caption_frame, text="", bg="#ecf0f1", font=("Arial", 12), wraplength=600)
    caption_label.pack(pady=10)

    def generate_and_display_caption():
        model = load_model()
        language = language_var.get()
        caption = generate_caption(file_path, model, tokenizer, language=language)
        add_to_history(file_path, caption)
        caption_label.config(text=f"{caption}")
        caption_frame.config(bg="#3498db")  # Mettre un fond bleu au cadre du sous-titre

    generate_button = tk.Button(
        button_frame, text="Générer le sous-titre", bg="#27ae60", fg="white", font=("Arial", 10, "bold"),
        command=generate_and_display_caption
    )
    generate_button.pack(fill="x", pady=10)

    speak_button = tk.Button(
        button_frame, text="Écouter le sous-titre", bg="#2980b9", fg="white", font=("Arial", 10, "bold"),
        command=lambda: play_caption(caption_label.cget("text"))
    )
    speak_button.pack(fill="x", pady=10)


def show_history():
    clear_main_frame()
    if not history:
        history_label = tk.Label(main_frame, text="Aucun historique disponible.", bg="#ecf0f1", font=("Arial", 12))
        history_label.pack(expand=True)
    else:
        for i, (image_path, caption) in enumerate(history):
            tk.Label(main_frame, text=f"Image {i + 1}: {os.path.basename(image_path)}", bg="#ecf0f1").pack()
            tk.Label(main_frame, text=f"Sous-titre: {caption}", bg="#ecf0f1", wraplength=600).pack()


def quit_program():
    root.destroy()


# Interface Graphique
root = tk.Tk()
root.title("Application de Sous-titrage d'Image")
root.geometry("900x600")
root.configure(bg="#f0f0f0")

# Tableau de bord à gauche
dashboard_frame = tk.Frame(root, bg="#2c3e50", width=200, height=600)
dashboard_frame.pack(side="left", fill="y")

# Cadre principal à droite
main_frame = tk.Frame(root, bg="#ecf0f1", width=700, height=600)
main_frame.pack(side="right", fill="both", expand=True)

# Ajouter le texte "Options" en haut de la barre de menu
options_label = tk.Label(dashboard_frame, text="Options", bg="#34495e", fg="white", font=("Arial", 14, "bold"))
options_label.pack(pady=20)

# Boutons du tableau de bord
home_button = tk.Button(dashboard_frame, text="Accueil", bg="#34495e", fg="white", font=("Arial", 12), command=show_home)
home_button.pack(fill="x", pady=10)

choose_button = tk.Button(dashboard_frame, text="Choisir une image", bg="#16a085", fg="white", font=("Arial", 12), command=choose_image)
choose_button.pack(fill="x", pady=10)

history_button = tk.Button(dashboard_frame, text="Historique", bg="#8e44ad", fg="white", font=("Arial", 12), command=show_history)
history_button.pack(fill="x", pady=10)

quit_button = tk.Button(dashboard_frame, text="Quitter", bg="#c0392b", fg="white", font=("Arial", 12), command=quit_program)
quit_button.pack(fill="x", pady=10)

# Afficher la page d'accueil
show_home()

root.mainloop()
