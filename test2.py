import os
import torch
import numpy as np
import torchvision.transforms as transforms
import torchvision.models as models

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Print CUDA availability status
if torch.cuda.is_available():
    print("CUDA is available. Using GPU.")
else:
    print("CUDA is not available. Using CPU.")

# Cache dictionaries for data and features
feature_cache = {}

# Load dataset helper with caching
def load_data(dataset_path):
    print(f"Loading data from: {dataset_path}")
    # Check if features for this dataset are already cached
    if dataset_path in feature_cache:
        print("Using cached data.")
        return feature_cache[dataset_path]

    # If not cached, load and process data
    t = torch.load(dataset_path)
    if "targets" in t.keys():
        data, targets = t['data'], t['targets']
        print(f"Data loaded with {len(data)} samples and {len(np.unique(targets))} unique classes.")
        feature_cache[dataset_path] = (data, targets)
        return data, targets
    else:
        data = t['data']
        print(f"Data loaded with {len(data)} samples.")
        feature_cache[dataset_path] = (data, None)
        return data, None

# Feature extraction with batch processing using Vision Transformer (ViT)
class ViTFeatureExtractor:
    def __init__(self, batch_size=32, cache_dir="feature_cache"):
        print("Initializing Vision Transformer model for feature extraction...")
        # Load a pre-trained ViT model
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

        # Cache for extracted features
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def extract_features(self, images, dataset_name):
        # Cache file path
        cache_file = os.path.join(self.cache_dir, f"{dataset_name}_features.npy")

        # Check if features are cached on disk
        if os.path.exists(cache_file):
            print(f"Using cached features from {cache_file}.")
            return np.load(cache_file)

        print("Extracting features...")
        features = []
        with torch.no_grad():  # No gradients needed during feature extraction
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i + self.batch_size]
                batch = torch.stack([self.transform(img) for img in batch]).to(device)  # Move data to GPU
                output = self.model(batch)  # The output of ViT model is a tensor of logits
                batch_features = output.cpu().numpy()  # Use the logits as features
                features.append(batch_features)
                print(f"Processed batch {i // self.batch_size + 1} / {len(images) // self.batch_size}")

                # Clear unused GPU memory after each batch
                torch.cuda.empty_cache()

        extracted_features = np.vstack(features)
        # Cache the extracted features
        np.save(cache_file, extracted_features)
        print(f"Features saved to cache at {cache_file}.")
        return extracted_features

# Extract features for all datasets (training and heldout datasets)
def extract_all_features(dataset_paths, heldout_paths, feature_extractor):
    all_features = {}
    
    # Extract features for training datasets
    print("Extracting features for training datasets...")
    for i, dataset_path in enumerate(dataset_paths):
        X_train, y_train = load_data(dataset_path)
        X_train_features = feature_extractor.extract_features(X_train, f"train_dataset_{i}")
        all_features[f"train_dataset_{i}"] = (X_train_features, y_train)

    # Extract features for heldout datasets
    print("Extracting features for heldout datasets...")
    for i, heldout_path in enumerate(heldout_paths):
        X_test, y_test = load_data(heldout_path)
        X_test_features = feature_extractor.extract_features(X_test, f"heldout_dataset_{i}")
        all_features[f"heldout_dataset_{i}"] = (X_test_features, y_test)

    return all_features

# Dataset paths (update these paths with your actual dataset locations)
base = "E:/IITK/sem-1/ml/mini_project_2/dataset/part_one_dataset"
dataset_paths = [base + f"/train_data/{i}_train_data.tar.pth" for i in range(1, 11)]
heldout_paths = [base + f"/eval_data/{i}_eval_data.tar.pth" for i in range(1, 11)]

# Initialize ViT feature extractor
feature_extractor = ViTFeatureExtractor(batch_size=32)

# Extract features for all datasets (train and heldout datasets)
all_features = extract_all_features(dataset_paths, heldout_paths, feature_extractor)
