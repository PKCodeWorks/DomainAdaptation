import torch
import numpy as np
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.metrics import accuracy_score
from PIL import Image

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hybrid Feature Extractor: ResNet + ViT with Data Augmentation
class HybridFeatureExtractor:
    def __init__(self, batch_size=32):
        print("Initializing ResNet and Vision Transformer models for feature extraction with data augmentation...")
        self.resnet = models.resnet50(pretrained=True)
        self.resnet.fc = torch.nn.Identity()  # Extract features before classification layer
        self.resnet.eval()

        self.vit = models.vit_b_16(pretrained=True)
        self.vit.heads.head = torch.nn.Identity()  # Extract features before classification layer
        self.vit.eval()

        self.batch_size = batch_size

        # Data augmentation pipeline
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224),  # Random resize and crop
            transforms.RandomHorizontalFlip(),  # Random horizontal flip
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Move models to GPU if available
        self.resnet.to(device)
        self.vit.to(device)
        print(f"Models moved to: {next(self.resnet.parameters()).device}")

    def extract_features(self, images):
        features = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i + self.batch_size]

                # Convert ndarray to PIL Image, then apply transformations
                batch = torch.stack([self.transform(Image.fromarray(img.astype('uint8'))) for img in batch]).to(device)

                # Extract ResNet and ViT features
                resnet_features = self.resnet(batch)
                vit_features = self.vit(batch)

                # Concatenate features from both models
                fused_features = torch.cat((resnet_features, vit_features), dim=1)
                features.append(fused_features.cpu().numpy())
        return np.vstack(features)

# Mahalanobis LwP Classifier
class MahalanobisLwPClassifier:
    def __init__(self):
        print("Initializing Mahalanobis LwP Classifier...")
        self.class_prototypes = {}

    def fit(self, X, y):
        print("Fitting the classifier...")
        unique_classes = np.unique(y)
        for cls in unique_classes:
            cls_samples = X[y == cls]
            class_mean = np.mean(cls_samples, axis=0)
            self.class_prototypes[cls] = class_mean
        print(f"Fitted classifier with {len(self.class_prototypes)} class prototypes.")

    def predict(self, X):
        print(f"Predicting for {len(X)} samples...")
        predictions = []
        for sample in X:
            min_dist = float('inf')
            best_class = None
            for cls, prototype in self.class_prototypes.items():
                dist = np.linalg.norm(sample - prototype)
                if dist < min_dist:
                    min_dist = dist
                    best_class = cls
            predictions.append(best_class)
        return np.array(predictions)

# Pseudo-Labeling with Confidence Thresholding
def generate_pseudo_labels(feature_extractor, classifier, dataset, confidence_threshold=0.9):
    features = feature_extractor.extract_features(dataset)
    predictions = classifier.predict(features)

    # Confidence filtering
    confidence_scores = []
    for feature in features:
        distances = [np.linalg.norm(feature - prototype) for prototype in classifier.class_prototypes.values()]
        min_dist = min(distances)
        confidence = np.exp(-min_dist)  # Convert distance to confidence
        confidence_scores.append(confidence)

    # Keep only the high-confidence pseudo-labels
    high_confidence_samples = [i for i, score in enumerate(confidence_scores) if score > confidence_threshold]

    # Assign pseudo-labels based on high confidence
    pseudo_labels = predictions[high_confidence_samples]
    return features[high_confidence_samples], pseudo_labels

# RandMix: Random Mix of Two Images
def randmix(images, labels, alpha=0.5):
    idx1, idx2 = np.random.choice(len(images), 2, replace=False)
    img1, img2 = images[idx1], images[idx2]
    label1, label2 = labels[idx1], labels[idx2]

    # Mix the images and the labels
    mixed_img = alpha * img1 + (1 - alpha) * img2
    mixed_label = label1 if np.random.rand() > 0.5 else label2  # Randomly choose between the two labels

    return mixed_img, mixed_label

# Sequential Learning with Model Update
def sequential_learning(datasets, heldout_datasets, batch_size=32, confidence_threshold=0.9, alpha=0.5):
    print("Starting sequential learning with T2PL and RandMix...")
    num_datasets = len(heldout_datasets)
    accuracies=[]

    # Initialize feature extractor and classifier
    feature_extractor = HybridFeatureExtractor(batch_size=batch_size)
    classifier = MahalanobisLwPClassifier()

    for i in range(num_datasets):
        # Load the next dataset
        model_accuracy = []
        X_new, y_new = load_data(datasets[i])

        if y_new is None:
            print("Generating pseudo-labels for target dataset...")
            X_new_features, pseudo_labels = generate_pseudo_labels(feature_extractor, classifier, X_new, confidence_threshold)

            # Apply RandMix on the pseudo-labeled data
            mixed_features, mixed_labels = [], []
            for j in range(len(X_new_features)):
                mixed_feature, mixed_label = randmix(X_new_features, pseudo_labels, alpha)
                mixed_features.append(mixed_feature)
                mixed_labels.append(mixed_label)

            # Update the model using mixed data
            classifier.fit(np.array(mixed_features), np.array(mixed_labels))
        else:
            X_train_features = feature_extractor.extract_features(X_new)
            classifier.fit(X_train_features, y_new)

        # Save the model
        model_filename = f"models/model_f{i+1}.pth"
        torch.save(classifier, model_filename)
        print(f"Model f{i+1} saved as {model_filename}")

        # Evaluate on held-out datasets
    #     for j in range(i + 1):
    #         X_test, y_test = load_data(heldout_datasets[j])
    #         if y_test is not None:
    #             X_test_features = feature_extractor.extract_features(X_test)
    #             y_pred_test = classifier.predict(X_test_features)
    #             accuracy = accuracy_score(y_test, y_pred_test)
    #             accuracies.append(accuracy)
    #             print(f"Accuracy of model f{i+1} on held-out dataset D{j+1}: {accuracy*100:.2f}%")

    # return accuracies
        for j in range(i+1):
            X_test, y_test = load_data(heldout_datasets[j])
            if y_test is not None:
                X_test_features = feature_extractor.extract_features(X_test)
                y_pred_test = classifier.predict(X_test_features)
                accuracy = accuracy_score(y_test, y_pred_test)
                model_accuracy.append(accuracy)
                print(f"Accuracy of model f{i+1} on held-out dataset D{j+1}: {accuracy*100:.2f}%")

        accuracies.append(model_accuracy)
        print(accuracies)
    return model_accuracy

# Load dataset function
def load_data(dataset_path):
    try:
        data_dict = torch.load(dataset_path)
        data, targets = data_dict.get('data', None), data_dict.get('targets', None)
        return data, targets
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None, None

# Dataset paths
base = "dataset/part_one_dataset"
first_dataset_paths = [base + f"/train_data/{i}_train_data.tar.pth" for i in range(1, 11)]
heldout_paths = [base + f"/eval_data/{i}_eval_data.tar.pth" for i in range(1, 11)]
first_heldout_paths = heldout_paths

base = "dataset/part_two_dataset"
second_dataset_paths = [base + f"/train_data/{i}_train_data.tar.pth" for i in range(1, 11)]
second_heldout_paths = [base + f"/eval_data/{i}_eval_data.tar.pth" for i in range(1, 11)]
all_dataset_paths = first_dataset_paths + second_dataset_paths
all_heldout_paths = first_heldout_paths + second_heldout_paths

# Run sequential learning
accuracy_matrix = sequential_learning(all_dataset_paths, all_heldout_paths)
