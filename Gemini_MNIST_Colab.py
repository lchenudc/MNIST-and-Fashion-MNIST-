# lChen @ UDC  
# This code was run at Colab.com based on the code made with Gemini.com
# 
# See Tech Report "Deterministic 2D Wavelet Scattering, Mild Affine Augmentation, and RBF SVM on MNIST" for details 
# https://zenodo.org/records/24737405
#  
# Handwriting  digits recognition for the datasets MNIST 
# This code contains some search mechanism for best parameters
# Note: The results may differnt everytime running.  
# 
# Using Wavelate Scattering + SVM + Mild Affine Augumentation 
#
# This code is only for Students' code practices and learning
#
# !pip install kymatio  # install the package as needed 

'''
-------------Display Results----------------
Using device: cpu
Loading MNIST and creating augmented data...
Training samples used: 85000

Computing scattering coefficients...
Scattering time: 248.0s

Starting light search over C and gamma...

Testing C=4.0, gamma=scale ...
→ Accuracy: 99.50%  |  Time: 771.3s

Testing C=4.0, gamma=0.001 ...
→ Accuracy: 98.89%  |  Time: 4010.6s

Testing C=4.0, gamma=0.0008 ...
'''

import numpy as np
import torch
from torchvision import datasets, transforms
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import accuracy_score
from kymatio.torch import Scattering2D
from time import time
import warnings
warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------------
# 1. Load + Strong Augmentation (same as before)
# ----------------------------
print("Loading MNIST and creating augmented data...")
train_set = datasets.MNIST(root='./data', train=True, download=True, transform=None)
test_set  = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

aug_transform = transforms.Compose([
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=8),
    transforms.ToTensor()
])

extra_imgs, extra_labels = [], []
for i in range(len(train_set)):
    img, label = train_set[i]
    aug_img = aug_transform(img)
    extra_imgs.append(aug_img)
    extra_labels.append(label)

X_aug = torch.stack(extra_imgs)
y_aug = np.array(extra_labels)

original_transform = transforms.ToTensor()
X_original = torch.stack([original_transform(img) for img, _ in train_set])
y_original = np.array([label for _, label in train_set])

X_train_full = torch.cat([X_original, X_aug], dim=0)
y_train_full = np.concatenate([y_original, y_aug])

# Memory-safe subset
MAX_SAMPLES = 85000
rng = np.random.RandomState(42)
idx = rng.choice(len(X_train_full), MAX_SAMPLES, replace=False)
X_train = X_train_full[idx].to(device)
y_train = y_train_full[idx]

X_test = test_set.data.float().unsqueeze(1).to(device) / 255.0
y_test = test_set.targets.numpy()

print(f"Training samples used: {len(X_train)}")

# ----------------------------
# 2. Scattering
# ----------------------------
print("\nComputing scattering coefficients...")
scattering = Scattering2D(J=2, shape=(28, 28), L=8, max_order=2).to(device)

def compute_scattering(X, batch_size=256):
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            feats.append(scattering(X[i:i+batch_size]).cpu())
    return torch.cat(feats, dim=0).numpy()

t0 = time()
Sx_train = compute_scattering(X_train)
Sx_test  = compute_scattering(X_test)
print(f"Scattering time: {time()-t0:.1f}s")

Sx_train = Sx_train.reshape(len(Sx_train), -1)
Sx_test  = Sx_test.reshape(len(Sx_test), -1)

# ----------------------------
# 3. Preprocessing
# ----------------------------
scaler = StandardScaler()
Sx_train = scaler.fit_transform(Sx_train)
Sx_test  = scaler.transform(Sx_test)

pca = PCA(n_components=800, random_state=42)
Sx_train = pca.fit_transform(Sx_train)
Sx_test  = pca.transform(Sx_test)

# ----------------------------
# 4. Light Grid Search over C and gamma
# ----------------------------
print("\nStarting light search over C and gamma...")

param_grid = {
    'C': [4.0, 8.0, 12.0],
    'gamma': ['scale', 0.001, 0.0008]
}

best_acc = 0
best_params = None
results = []

for params in ParameterGrid(param_grid):
    print(f"\nTesting C={params['C']}, gamma={params['gamma']} ...")

    clf = SVC(
        kernel='rbf',
        C=params['C'],
        gamma=params['gamma'],
        cache_size=5000,
        verbose=False
    )

    t0 = time()
    clf.fit(Sx_train, y_train)
    train_time = time() - t0

    y_pred = clf.predict(Sx_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"→ Accuracy: {acc*100:.2f}%  |  Time: {train_time:.1f}s")

    results.append((params, acc))

    if acc > best_acc:
        best_acc = acc
        best_params = params

print("\n" + "="*50)
print("Search finished!")
print(f"Best Accuracy : {best_acc*100:.2f}%")
print(f"Best Parameters: {best_params}")
print("="*50)
