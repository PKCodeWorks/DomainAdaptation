import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.metrics import accuracy_score
from scipy.spatial import distance
from sklearn.covariance import EmpiricalCovariance

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Print CUDA availability status
if torch.cuda.is_available():
    print("CUDA is available. Using GPU.")
else:
    print("CUDA is not available. Using CPU.")

# Load dataset helper
def load_data(dataset_path):
    print(f"Loading data from: {dataset_path}")
    t = torch.load(dataset_path)
    if "targets" in t.keys():
        data, targets = t['data'], t['targets']
        print(f"Data loaded with {len(data)} samples and {len(np.unique(targets))} unique classes.")
        return data, targets
    else:
        data = t['data']
        print(f"Data loaded with {len(data)} samples.")
    return data, None

# RandMix augmentation function
def randmix(images, alpha=0.5):
    print("Applying RandMix augmentation...")
    augmented_images = []
    num_images = len(images)
    for img in images:
        rand_idx = np.random.randint(num_images)
        rand_img = images[rand_idx]
        mixed_img = alpha * img + (1 - alpha) * rand_img
        mixed_img = np.clip(mixed_img, 0, 255).astype(np.uint8)
        augmented_images.append(mixed_img)
    print(f"Augmented {len(augmented_images)} images.")
    return np.array(augmented_images)

# Feature extraction with batch processing using ResNet-50
class ResNetFeatureExtractor:
    def __init__(self, batch_size=64):
        print("Initializing ResNet-50 model for feature extraction...")
        self.model = models.resnet50(pretrained=True)
        self.model = nn.Sequential(*list(self.model.children())[:-1])  # Remove fully connected layer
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
        print("Extracting features...")
        features = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i + self.batch_size]
                batch = torch.stack([self.transform(img) for img in batch]).to(device)  # Move data to GPU
                batch_features = self.model(batch).squeeze().cpu().numpy()  # Ensure output is moved back to CPU
                features.append(batch_features)
                print(f"Processed batch {i // self.batch_size + 1} / {len(images) // self.batch_size}")
        print(f"Extracted features for {len(images)} images.")
        return np.vstack(features)

# Mahalanobis Distance LwP Classifier
class MahalanobisLwPClassifier:
    def __init__(self):
        print("Initializing Mahalanobis LwP Classifier...")
        self.class_prototypes = {}
        self.class_covariances = {}

    def fit(self, X, y):
        print("Fitting the classifier...")
        unique_classes = np.unique(y)
        for cls in unique_classes:
            cls_samples = X[y == cls]
            class_mean = np.mean(cls_samples, axis=0)
            self.class_prototypes[cls] = class_mean
            cov_estimator = EmpiricalCovariance().fit(cls_samples)
            self.class_covariances[cls] = cov_estimator.covariance_
        print(f"Fitted classifier with {len(self.class_prototypes)} class prototypes.")

    def predict(self, X):
        print(f"Predicting for {len(X)} samples...")
        predictions = []
        for sample in X:
            min_dist = float('inf')
            best_class = None
            for cls, prototype in self.class_prototypes.items():
                cov_matrix = self.class_covariances[cls]
                dist = distance.mahalanobis(sample, prototype, np.linalg.inv(cov_matrix))
                if dist < min_dist:
                    min_dist = dist
                    best_class = cls
            predictions.append(best_class)
        print(f"Predicted {len(predictions)} labels.")
        return np.array(predictions)

# Sequential Training with Prototype Learning (LwP)
def sequential_training(datasets, heldout_datasets, num_classes=10, alpha=0.1, batch_size=32):
    print("Starting sequential training...")
    num_datasets = len(datasets)
    accuracy_matrix = np.zeros((num_datasets, num_datasets))

    # Load initial labeled dataset D1
    X_train, y_train = load_data(datasets[0])

    # Apply RandMix augmentation
    X_train_augmented = randmix(X_train)

    # Feature extraction for the labeled dataset using ResNet-50
    feature_extractor = ResNetFeatureExtractor(batch_size=batch_size)
    X_train_features = feature_extractor.extract_features(X_train)
    X_train_augmented_features = feature_extractor.extract_features(X_train_augmented)

    # Combine original and augmented features
    X_combined = np.vstack((X_train_features, X_train_augmented_features))
    y_combined = np.hstack((y_train, y_train))

    # Train Mahalanobis LwP classifier with labeled data
    classifier = MahalanobisLwPClassifier()
    classifier.fit(X_combined, y_combined)

    for i in range(1, num_datasets):
        print(f"Training with dataset {i+1}...")
        # Load dataset Di (unlabeled) and apply RandMix augmentation and feature extraction
        X_unlabeled, _ = load_data(datasets[i])
        X_unlabeled_augmented = randmix(X_unlabeled)
        
        # Extract features
        X_unlabeled_features = feature_extractor.extract_features(X_unlabeled)
        X_unlabeled_augmented_features = feature_extractor.extract_features(X_unlabeled_augmented)
        
        # Combine original and augmented unlabeled data
        X_unlabeled_combined = np.vstack((X_unlabeled_features, X_unlabeled_augmented_features))

        # Generate pseudo-labels based on current classifier
        pseudo_labels = classifier.predict(X_unlabeled_combined)

        # Update classifier with new pseudo-labeled data
        X_combined = np.vstack((X_combined, X_unlabeled_combined))
        y_combined = np.hstack((y_combined, pseudo_labels))
        classifier.fit(X_combined, y_combined)  # Refit with new pseudo-labeled data

        # Evaluate on all held-out datasets up to the ith set
        for j in range(i + 1):
            print(f"Evaluating on held-out dataset {j+1}...")
            X_heldout, y_heldout = load_data(heldout_datasets[j])
            X_heldout_features = feature_extractor.extract_features(X_heldout)
            
            # Predict and calculate accuracy
            predictions = classifier.predict(X_heldout_features)
            accuracy = accuracy_score(y_heldout, predictions)
            accuracy_matrix[i, j] = accuracy
            print(f"Accuracy on held-out dataset {j+1}: {accuracy * 100:.2f}%")

    print("Training completed.")
    return classifier, accuracy_matrix

# Paths to CIFAR-10 subset datasets
base = "E:\\IITK\\sem-1\\ml\\mini_project_2\\dataset\\part_one_dataset"
dataset_paths = [base + f"/train_data/{i}_train_data.tar.pth" for i in range(1, 11)]
heldout_paths = [base + f"/eval_data/{i}_eval_data.tar.pth" for i in range(1, 11)]

# Perform sequential training and get accuracy matrix
classifier, accuracy_matrix = sequential_training(dataset_paths, heldout_paths, batch_size=32)

# Display or save the accuracy matrix
print("Accuracy Matrix (Models vs. Held-out Sets):")
print(accuracy_matrix)
