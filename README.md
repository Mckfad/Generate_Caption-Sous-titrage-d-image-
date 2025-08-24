Présentation Générale 

Le sous-titrage d’image consiste à générer une description en langage naturel du 
contenu et du contexte d’une image. Il peut être utile pour des applications telles que 
l’accessibilité, l’éducation ou le divertissement. Pour effectuer le sous-titrage d’image, 
vous pouvez utiliser une combinaison de techniques de vision par ordinateur et de 
traitement du langage naturel, telles que les réseaux neuronaux convolutifs et les 
réseaux neuronaux récurrents, pour encoder les caractéristiques de l’image et 
décoder les mots de légende. Ensuite, vous pouvez appliquer des modèles 
d’apprentissage automatique, tels que des mécanismes d’attention, la recherche de 
faisceaux ou l’apprentissage par renforcement, pour améliorer la qualité et la diversité 
des sous-titres. Vous pouvez également utiliser le sous-titrage d’image pour effectuer 
des tâches telles que la recherche d’images, le résumé d’images ou la traduction 
d’images.

 1- DONNEES UTILISEES
 
 Les données utilisées sont celles sur le site officiel du dataset MSCOCO.
 • Images d’entraînement : train2017 (une base de 118 287 images de ~19 Go)
 • Images de validation : val2017 (une base de 5002 images de ~1 Go)
 • Annotations pour entraînement et validation : captions_trainval2017 (~241 Mo)
 • Après extraction, on a créé le fichier captions.json : Correspondances entre noms d’images et
 légendes.
 
 2-CREATION DU MODELE
 
 2.1 ) Définition des classes du modèle
 Cette étape consiste à définir les composants du modèle, qui comprend à la fois un encodeur CNN pour
 extraire les caractéristiques de l’image et un décodeur RNN pour générer la légende.
 Détails
 
 • CNNEncoder : Cette classe est responsable de l’extraction des caractéristiques de l’image. Elle
 utilise un réseau de neurones pré-entraîné ResNet50, un modèle CNN largement utilisé pour
 l’extraction des caractéristiques visuelles.– Pourquoi utiliser un CNN? Le CNN permet de traiter efficacement les informations
 visuelles d’une image, en détectant des objets, des formes, des textures, etc.– Leréseau ResNet50 est choisi pour ses performances en extraction de caractéristiques et sa
 capacité à gérer les images complexes sans trop de sur-apprentissage, grâce à des “connexions
 résiduelles”.– L’extraction des caractéristiques est suivie d’une couche linéaire pour réduire la dimension
 des caractéristiques extraites et les rendre compatibles avec l’entrée du décodeur.
 • RNNDecoder : Cette classe est responsable de la génération de la légende en utilisant les caractéris
tiques extraites de l’image.– Pourquoi utiliser un RNN? Les réseaux récurrents (RNN) sont bien adaptés aux tâches où
 la séquence d’éléments (ici, les mots d’une légende) doit être générée ou prédite de manière
 séquentielle.– Le décodeur utilise un LSTM (Long Short-Term Memory), une version améliorée du RNN
 traditionnel, pour générer la séquence des mots un par un.– Laséquence commence avec un token spécial (indiquant le début de la légende), et à chaque
 étape, l’LSTM prédit le mot suivant jusqu’à ce que le modèle génère un token spécial indiquant
 la fin de la légende.
 • ImageCaptioningModel : Cette classe combine l’encodeur CNN et le décodeur RNN pour créer un
 modèle complet. Elle prend une image en entrée et génère une légende correspondante.– Pourquoi cette combinaison? Cette étape permet d’intégrer les deux parties du modèle,
 garantissant que l’extraction des caractéristiques visuelles est suivie de la génération correcte
 de la légende en fonction de ces caractéristiques. 2.2 ) Classe pour le dataset
 Cette étape consiste à préparer les données d’entraînement, à savoir les images et leurs légendes, pour
 qu’elles puissent être utilisées dans le processus d’entraînement du modèle.
 Détails
 • CaptionDataset : Cette classe est un “Dataset” personnalisé pour gérer les images et leurs
 légendes correspondantes. Elle hérite de la classe Dataset de PyTorch, ce qui facilite l’intégration
 avec les outils de PyTorch pour l’entraînement.– Pourquoi un Dataset personnalisé? Il permet de charger et de transformer les données
 efficacement en utilisant des méthodes comme __getitem__ et __len__. Il prend en charge la
 lecture des images et de leurs légendes associées depuis un fichier JSON, tout en appliquant les
 transformations nécessaires pour le prétraitement des images (comme le redimensionnement
 et la normalisation).– Les légendes sont tokenisées à l’aide du tokenizer de BERT. Cela permet de transformer
 les mots en indices numériques que le modèle peut traiter. Chaque légende est tronquée ou
 complétée pour s’assurer qu’elle respecte la longueur maximale de max_length.
 
 2.3 ) Entraînement du modèle
 
 L’objectif de cette étape est d’entraîner le modèle d’Image Captioning en utilisant les données préparées
 (images et légendes).
 Détails
 • train_and_save_model : Cette fonction entraîne le modèle en utilisant le Dataset préparé et en
 optimisant ses paramètres pour qu’il apprenne à générer des légendes de manière précise.– Préparation des données : Un DataLoader est utilisé pour charger les données en batchs
 (groupes d’images et de légendes) pendant l’entraînement. Cela permet de traiter efficacement
 les données et d’optimiser l’utilisation des ressources (mémoire et calcul).– Optimisation du modèle : La fonction de perte utilisée est CrossEntropyLoss, qui mesure
 la différence entre les prédictions du modèle et les véritables légendes (cibles). L’optimiseur
 Adamest utilisé pour ajuster les poids du modèle en fonction de la perte.– Processus d’entraînement :
 * Lemodèle génère des prédictions de légendes pour chaque image.
 * Laperte est calculée pour chaque batch, et les gradients sont rétropropagés pour ajuster
 les poids du modèle.
 * Ceprocessus est répété pour plusieurs époques, permettant au modèle d’améliorer pro
gressivement ses prédictions.– Pourquoi entraîner le modèle? L’entraînement permet au modèle de s’ajuster aux données
 et d’apprendre à générer des légendes cohérentes et précises en fonction des images d’entrée.

 2.4 ) Sauvegarde du modèle
 
 Cette étape consiste à enregistrer le modèle après son entraînement afin qu’il puisse être utilisé ultérieu
rement sans avoir besoin d’être réentraîné.

 3- METRIQUE DU SCOREMETEOR
 
 3.1 ) Définition des Entrées du calcul
 
 • Références (gold captions) : Ce sont les descriptions textuelles annotées manuellement pour
 une image. Elles représentent les vérités terrain.
 • Hypothèse (generated caption) : Il s’agit de la légende générée par le modèle.
 
 3.2 ) Alignement des mots
 
 • Les mots de l’hypothèse sont alignés avec les mots de chaque référence pour maximiser les
 correspondances. Cela inclut :– Correspondance exacte : Les mots identiques dans l’hypothèse et la référence.– Stemming: Les mots ayant des racines similaires sont également alignés (exemple : run et
 running).–  Synonymes : Les mots ayant des significations similaires sont aussi considérés comme
 correspondants (via des bases comme WordNet).
 • Chaque mot aligné a un score de 1. Points Clés
 • METEORestconçu pour mieux refléter la qualité linguistique et la similarité sémantique qu’une
 métrique comme BLEU.
 • Il tient compte de :– Synonymie.– Flexibilité linguistique (pluriels, racines des mots, etc.).– Structure et continuité des alignements.
 
 4- SCORE METEOR DUMODELE
 
 Le programme affiche un score METEOR de 0.2149 qui est une mesure respectable, surtout que le modèle
 de génération de légendes est dans une phase initiale et a été entraîné avec des ressources limitées.
 
 4.1 ) Intervalle typique des scores METEOR :
 
 • Les scores METEOR sont généralement compris entre 0 et 1, où 1 représente une correspondance
 parfaite.
 • Unscore de 0.2-0.3 est courant pour les modèles basiques ou pré-entraînés sur des ensembles de
 données génériques.
 • Quesignifie 0.2149?– Cela indique que le modèle génère des légendes qui partagent des mots ou synonymes avec
 les références, mais qu’il peut y avoir des lacunes dans la structure grammaticale ou dans la
 compréhension contextuelle.
 
 4.2 ) Facteurs à examiner
 
 • Données d’entraînement : On doit s’assurer que les données utilisées pour entraîner le modèle
 sont suffisantes en taille et bien plus adaptées à la tâche.
 • Nombre d’epochs : Si le modèle a été sous-entraîné, on peut augmenter le nombre d’époques.
