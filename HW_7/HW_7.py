#======================================
#       import the libraries
#======================================
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine



#========================================
#      import the dataset
#========================================
wine = load_wine()
X = wine.data
y = wine.target


#%%
#===========================================================================================
#       Splitting the dataset into the Training set and Test set
#===========================================================================================
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)


#====================================================
#         Z_score normalize
#====================================================
from sklearn.preprocessing import StandardScaler
scaler= StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)



#====================================================
#        KNeighborsClassifier
#====================================================
from sklearn.neighbors import KNeighborsClassifier
knn_model_1 = KNeighborsClassifier(n_neighbors=3)
knn_model_1.fit(x_train, y_train)

#===================================================
#      prediction
#===================================================
y_pred = knn_model_1.predict(x_test)


#==================================================
#        accuracy
#==================================================
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print(f"model accuracy:{accuracy}, ({accuracy*100:.1f}%)")




#===================================
#         PCA
#===================================
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
train_pca = pca.fit_transform(x_train)
test_pca = pca.transform(x_test)
#===================================
#        KNeighborsClassifier
#===================================
knn_model_2 = KNeighborsClassifier(n_neighbors=3)
knn_model_2.fit(train_pca, y_train)

#===================================================
#      prediction
#===================================================
y_pre_pca = knn_model_2.predict(test_pca)

#==================================================
#        accuracy
#==================================================
accuracy_pca = accuracy_score(y_test, y_pre_pca)
print(f"model accuracy (pca):{accuracy_pca}, ({accuracy_pca*100:.1f}%)")





#================================================
#         Rule Base
#================================================
for i, name in enumerate(wine.feature_names):
    if name == 'alcohol':
        print(f"the 'alcohol' index is {i}")  # ---> [0]

def rule_based(x_data) :
    y_pre_rule = []
    for feature in x_data:
        if feature[0] < 12:
             y_pre_rule.append(0)
        elif feature[0] < 13:
             y_pre_rule.append(1)
        else:
             y_pre_rule.append(2)
    return y_pre_rule

y_train_rule = rule_based(x_train)


#===================================
#        KNeighborsClassifier
#===================================
knn_model_3 = KNeighborsClassifier(n_neighbors=3)
knn_model_3.fit(x_train, y_train_rule)

#===================================================
#      prediction
#===================================================
y_pre_rule = knn_model_3.predict(x_test)

#==================================================
#        accuracy
#==================================================
accuracy_rule = accuracy_score(y_test, y_pre_rule)
print(f"model accuracy(rule):{accuracy_rule}, ({accuracy_rule*100:.1f}%)")




#=============================================
#         distance
#=============================================
from sklearn.covariance import EmpiricalCovariance
cov = EmpiricalCovariance().fit (x_train)
inv_cov = np.linalg.inv(cov.covariance_)

models = {
    "Euclidean": KNeighborsClassifier(n_neighbors=3, metric='euclidean'),
    "Manhattan": KNeighborsClassifier(n_neighbors=3, metric='manhattan'),
    "Chebyshev": KNeighborsClassifier(n_neighbors=3, metric='chebyshev'),
    "Cosine": KNeighborsClassifier(n_neighbors=3, metric='cosine'),
    "Mahalanobis": KNeighborsClassifier(
        n_neighbors=3,
        metric='mahalanobis',
        metric_params={'VI': inv_cov}   # 'VI' = inverse covariance
    ),
}

accuracies = {}
for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracies[name] = accuracy_score(y_test, y_pred)

print("Accuracies:", accuracies)


#=====================================
#    Decision boundary plotting
#=====================================
import matplotlib.pyplot as plt

X_pca_full = pca.transform(scaler.transform(X))

def plot_decision_boundary(model, X_pca_full, y, title, pca, scaler):
    x_min, x_max = X_pca_full[:, 0].min() - 1, X_pca_full[:, 0].max() + 1
    y_min, y_max = X_pca_full[:, 1].min() - 1, X_pca_full[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_4d_scaled = pca.inverse_transform(grid)

    Z = model.predict(grid_4d_scaled)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(5, 4))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    plt.scatter(X_pca_full[:, 0], X_pca_full[:, 1],
                c=y, cmap="viridis", edgecolors='k')
    plt.title(title)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.show()


# plot for each model
for name, model in models.items():
    plot_decision_boundary(model, X_pca_full, y,
                           f"KNN Decision Boundary — {name}", pca, scaler)





#=================knn metric=====================&
from sklearn.metrics import accuracy_score
metrics = ['euclidean', 'manhattan', 'mahalanobis', 'cosine','chebyshev']

for metric in metrics:
    if metric == 'mahalanobis':
        knn_model = KNeighborsClassifier(n_neighbors=3, metric=metric, metric_params={'V':np.cov(x_train.T)})
    else:
        knn_model = KNeighborsClassifier(n_neighbors=3, metric=metric)
    knn_model.fit(x_train, y_train)

    #==================predict=======================&

    y_pre = knn_model.predict(x_test)

    #=================accuracy=======================&

    accuracy = accuracy_score(y_test, y_pre)
    print(f'accuracy_knn_{metric}: {accuracy:.4f}')


#========================plot(decision boundary)=================&

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, metric in enumerate(metrics):
    if metric == 'mahalanobis':

        continue
    else:
        knn = KNeighborsClassifier(n_neighbors=3, metric=metric)

    knn.fit(train_pca[:, :2], y_train)

    # Create mesh grid
    h = 0.02
    x_min, x_max = train_pca[:, 0].min() - 0.5, train_pca[:, 0].max() + 0.5
    y_min, y_max = train_pca[:, 1].min() - 0.5, train_pca[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Predict on mesh
    Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot
    plt.sca(axes[idx])
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    scatter = plt.scatter(train_pca[:, 0], train_pca[:, 1],
                          c=y_train, cmap=plt.cm.coolwarm,
                          edgecolors='k', s=50)
    plt.title(f'KNN ({metric})')
    plt.xlabel('PC1')
    plt.ylabel('PC2')

# Hide empty subplots
for idx in range(len(metrics), len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.show()



