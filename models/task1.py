import os
import torch
import numpy as np
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.metrics import accuracy_score

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ViT Feature Extractor
class ViTFeatureExtractor:
    def __init__(self, batch_size=32, cache_dir="feature_cache"):
        print("Initializing Vision Transformer model for feature extraction...")
        self.model = models.vit_b_16(pretrained=True)
        self.model.eval()
        self.batch_size = batch_size
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.model.to(device)  # Move model to GPU if available
        print(f"Model moved to: {next(self.model.parameters()).device}")

    def extract_features(self, images):
        features = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i + self.batch_size]
                batch = torch.stack([self.transform(img) for img in batch]).to(device)  # Move data to GPU
                output = self.model(batch)
                features.append(output.cpu().numpy())
        return np.vstack(features)

# LwP Classifier (Linear with Prototypes)
class MahalanobisLwPClassifier:
    def __init__(self):
        print("Initializing Mahalanobis LwP Classifier...")
        self.class_prototypes = {}

    def fit(self, X, y):
        if y is None:
            print("No target labels provided for fitting. Skipping training.")
            return
        print("Fitting the classifier...")
        unique_classes = np.unique(y)
        for cls in unique_classes:
            cls_samples = X[y == cls]
            class_mean = np.mean(cls_samples, axis=0)
            self.class_prototypes[cls] = class_mean
        print(f"Fitted classifier with {len(self.class_prototypes)} class prototypes.")

    def predict(self, X):
        if not self.class_prototypes:
            print("No class prototypes available for prediction. Returning None.")
            return None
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

# Sequential Learning with Model Update
def sequential_learning(datasets, heldout_datasets, num_classes=10, batch_size=32):
    print("Starting sequential learning...")
    num_datasets = len(datasets)
    accuracy_matrix = np.zeros((num_datasets, num_datasets))  # Initialize accuracy matrix

    # Initialize ViT Feature Extractor
    feature_extractor = ViTFeatureExtractor(batch_size=batch_size)




    # Sequentially update models
    for i in range(0, num_datasets):
        # Load the next dataset and get predicted labels
        X_new, y_new = load_data(datasets[i])

        if y_new is None:
            #print("pavan-------")
            X_new_features = feature_extractor.extract_features(X_new)
            if classifier:
                y_pred = classifier.predict(X_new_features)

                # Update the model using predicted labels
                classifier = MahalanobisLwPClassifier()
                classifier.fit(X_new_features, y_pred)
        else:
            X_train_features = feature_extractor.extract_features(X_new)
            classifier = MahalanobisLwPClassifier()
            classifier.fit(X_train_features, y_new)

        # Save the model after every update (e.g., f1.pth, f2.pth, ...)
        model_filename = f"models/model_f{i+1}.pth"
        torch.save(classifier, model_filename)
        print(f"Model f{i+1} saved as {model_filename}")

        for j in range(i+1):
            X_test, y_test = load_data(heldout_datasets[j])
            if y_test is not None:
                X_test_features = feature_extractor.extract_features(X_test)
                y_pred_test = classifier.predict(X_test_features)
                accuracy = accuracy_score(y_test, y_pred_test)
                accuracy_matrix[i, j] = accuracy
                print(f"Accuracy of model f{i+1} on held-out dataset D{j+1}: {accuracy*100:.2f}%")

    return accuracy_matrix

# Load dataset function (using torch.load as provided)
def load_data(dataset_path):
    try:
        # Load the data from the .tar.pth file
        data_dict = torch.load(dataset_path)
        print(f"Loaded data from {dataset_path}. Keys: {data_dict.keys()}")
        data, targets = data_dict.get('data', None), data_dict.get('targets', None)

        # Check if targets are available
        if targets is None:
            print(f"No targets found in dataset: {dataset_path}")
        return data, targets
    except Exception as e:
        print(f"Error loading dataset from {dataset_path}: {str(e)}")
        return None, None

# Dataset paths (replace with actual paths)
base = "dataset/part_one_dataset"
dataset_paths = [base + f"/train_data/{i}_train_data.tar.pth" for i in range(1, 11)]
heldout_paths = [base + f"/eval_data/{i}_eval_data.tar.pth" for i in range(1, 11)]

# Run sequential learning
accuracy_matrix = sequential_learning(dataset_paths, heldout_paths)
