# lChen @ UDC  
# This code was run at Colab.com based on the code made with Grog.com and Colab.com
# 
# See Tech Report "Scattering Transforms and Classical Data Augmentation Practice" for details 
# https://zenodo.org/records/24736107
#  
# Handwriting  digits recognition for the datasets MNIST
# 
# Using Wavelate Scattering + SVM + Augumentation 
#
# This code is only for Students' code practices and learning
#
# !pip install kymatio  # install the package as needed 

'''
-------------Display Results----------------
Using device: cpu
Loading MNIST...
Creating augmented training data...
Training size after augmentation: 120000

Computing scattering coefficients...
Scattering time: 341.3s

Training Gaussian SVM on augmented data...
[LibSVM]Training time: 1043.4s

Test Accuracy: 99.41%
Test Error   : 0.59%
'''

import numpy as np
import torch
from torchvision import datasets, transforms
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from kymatio.torch import Scattering2D
from time import time
import warnings
warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------------
# 1. Load MNIST
# ----------------------------
print("Loading MNIST...")
transform = transforms.Compose([transforms.ToTensor()])
train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_set  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

X_train_full = train_set.data.float().unsqueeze(1) / 255.0
y_train_full = train_set.targets.numpy()
X_test = test_set.data.float().unsqueeze(1) / 255.0
y_test = test_set.targets.numpy()

# ----------------------------
# 2. Simple classical augmentation (rotation + shift)
# ----------------------------
print("Creating augmented training data...")

# Input to aug_transform is already a Tensor, so we remove transforms.ToTensor()
aug_transform = transforms.Compose([
    transforms.RandomRotation(degrees=12),
    transforms.RandomAffine(degrees=0, translate=(0.07, 0.07))
])

# Create extra augmented samples
extra_imgs = []
extra_labels = []

for i in range(len(train_set)):
    img, label = train_set[i]
    # original is already included later
    for _ in range(1):  # generate 1 extra version per image → doubles the data
        aug_img = aug_transform(img)
        extra_imgs.append(aug_img)
        extra_labels.append(label)

X_aug = torch.stack(extra_imgs)
y_aug = np.array(extra_labels)

# Combine original + augmented
X_train = torch.cat([X_train_full, X_aug], dim=0)
y_train = np.concatenate([y_train_full, y_aug])

print(f"Training size after augmentation: {len(X_train)}")

X_train = X_train.to(device)

X_test = X_test.to(device)

# ----------------------------
# 3. Scattering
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
# 4. Preprocessing
# ----------------------------
scaler = StandardScaler()
Sx_train = scaler.fit_transform(Sx_train)
Sx_test  = scaler.transform(Sx_test)

pca = PCA(n_components=800, random_state=42)
Sx_train = pca.fit_transform(Sx_train)
Sx_test  = pca.transform(Sx_test)

# ----------------------------
# 5. Train on augmented data
# ----------------------------
print("\nTraining Gaussian SVM on augmented data...")

clf = SVC(
    kernel='rbf',
    C=8.0,
    gamma='scale',
    cache_size=8000,
    verbose=True
)

t0 = time()
clf.fit(Sx_train, y_train)
print(f"Training time: {time()-t0:.1f}s")

# ----------------------------
# 6. Evaluate
# ----------------------------
y_pred = clf.predict(Sx_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print(f"Test Error   : {(1-acc)*100:.2f}%")
