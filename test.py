import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cdist
import torch

# Load dataset helper (assuming CIFAR-10 dataset subsets are organized in folders)
def load_data(dataset_path):
    # print("load_data",dataset_path)
    # Implement data loading here; for CIFAR-10 subset images and labels
    # Should return data in the form: features, labels
    t = torch.load(dataset_path)
    # print(t.keys()) # it will print data and targets
    if "targets" in t.keys():
      data, targets = t['data'], t['targets']
      return data, targets
    else:
      data = t['data']
    return data, None

# Placeholder for feature extraction
def extract_features(images):
    # Implement feature extraction here, e.g., CNN features or kernel transformations

    # rbf kernel
    from sklearn.metrics.pairwise import rbf_kernel
    images = images.reshape(images.shape[0], -1)
    images = rbf_kernel(images, images, 0.1)

    return images  # Modify based on the feature extraction approach

# Initialize prototypes using labeled dataset D1
def initialize_prototypes(X, y, num_classes):
    # print("initialize_prototypes",X, y, num_classes)
    prototypes = []
    for label in range(num_classes):
        class_data = X[y == label]
        prototype = class_data.mean(axis=0)  # Mean vector for each class
        prototypes.append(prototype)
    return np.array(prototypes)

# Classify data using nearest prototype
def classify_with_prototypes(X, prototypes):
    # print("classify_with_prototypes",X, prototypes)
    # Calculate distances to each prototype and assign to the nearest
    distances = cdist(X, prototypes, metric='euclidean')
    labels = np.argmin(distances, axis=1)
    return labels

# Update prototypes with new pseudo-labeled data
def update_prototypes(prototypes, X, pseudo_labels, alpha=0.1):
    # Incrementally update each prototype based on pseudo-labeled data
    for label in range(len(prototypes)):
        class_data = X[pseudo_labels == label]
        if len(class_data) > 0:
            prototype_update = class_data.mean(axis=0)
            prototypes[label] = (1 - alpha) * prototypes[label] + alpha * prototype_update
    return prototypes

# Sequential Training with Prototype Learning (LwP)
def sequential_training(datasets, heldout_datasets, num_classes=10):
    # print("sequential_training:",datasets, heldout_datasets, num_classes)
    num_datasets = len(datasets)
    accuracy_matrix = np.zeros((num_datasets, num_datasets))

    # Load initial labeled dataset D1
    X_train, y_train = load_data(datasets[0])
    X_train = extract_features(X_train)

    # Initialize prototypes from labeled data in D1
    prototypes = initialize_prototypes(X_train, y_train, num_classes)

    for i in range(1, num_datasets):
        # Load dataset Di (unlabeled) and apply feature extraction
        X_unlabeled, _ = load_data(datasets[i])
        X_unlabeled = extract_features(X_unlabeled)

        # Generate pseudo-labels based on nearest prototypes
        pseudo_labels = classify_with_prototypes(X_unlabeled, prototypes)

        # Update prototypes using pseudo-labeled data
        prototypes = update_prototypes(prototypes, X_unlabeled, pseudo_labels)

        # Evaluate current prototypes on all held-out datasets up to ith held-out set
        for j in range(i + 1):
            X_heldout, y_heldout = load_data(heldout_datasets[j])
            X_heldout = extract_features(X_heldout)

            # Predict held-out data labels and calculate accuracy
            predictions = classify_with_prototypes(X_heldout, prototypes)
            accuracy = accuracy_score(y_heldout, predictions)
            accuracy_matrix[i, j] = accuracy

    return prototypes, accuracy_matrix


# Paths to CIFAR-10 subset datasets
base ="/content/drive/MyDrive/M TECH/ML/mini-project-2/dataset/part_one_dataset/"

dataset_paths = []  # Replace with actual paths
heldout_paths = []
for i in range(1,10+1):
  dataset_paths.append(base+f"train_data/{i}_train_data.tar.pth")
  heldout_paths.append(base+f"eval_data/{i}_eval_data.tar.pth")

# Perform sequential training and get accuracy matrix
prototypes, accuracy_matrix = sequential_training(dataset_paths, heldout_paths)

# Display or save the accuracy matrix
print("Accuracy Matrix (Models vs. Held-out Sets):")
print(accuracy_matrix)