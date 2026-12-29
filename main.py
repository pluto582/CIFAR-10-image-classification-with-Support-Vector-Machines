import numpy as np 
import torch
import pickle
import time
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
import matplotlib.pyplot as plt
filePath = "cifar-10-batches-py"


datalist = []
labellist = []

#getting train data ready
for i in range(1,6):
    with open(filePath + "/data_batch_" + str(i),"rb") as f:
        d = pickle.load(f, encoding= "bytes")
        #fill list with data from dataset to later convert into a numpy array (each row is an entry each column is a pixels color)
        datalist.append(d[b"data"])
        labellist.append(d[b"labels"])

x_train = np.concatenate(datalist, axis=0)
y_train = np.concatenate(labellist, axis=0)

print("x train shape and y train shape:")
print(x_train.shape,y_train.shape)

#getting test data ready
with open(filePath + "/test_batch", "rb") as f:
    d = pickle.load(f, encoding = "bytes")
    x_test = np.array(d[b"data"])
    y_test = np.array(d[b"labels"])

del datalist, labellist, d #delete useless remains
print("x test shape and y test shape:")
print(x_test.shape, y_test.shape)

# scale pixels from 0-255 to 0-1
x_train = x_train.astype(np.float32) / 255
x_test = x_test.astype(np.float32) / 255

n_train = 5000
n_val = 5000

x_tr = x_train[:n_train]
y_tr = y_train[:n_train]

x_val  = x_train[n_train:n_val+n_train]
y_val  = y_train[n_train:n_val+n_train]

pca = PCA(n_components = 0.91) 
x_tr_pca = pca.fit_transform(x_tr)
x_val_pca = pca.transform(x_val)
print("after PCA:", x_tr_pca.shape, x_val_pca.shape)

#linear versiion
def train_svm(X, y, C, lr, steps):
    w = np.zeros(X.shape[1])
    b = 0.0
    costs = []

    for t in range(steps):
        scores = X @ w + b
        xi = np.maximum(0, 1 - y * scores)             
        costs.append(0.5 * w @ w + C * xi.sum())

        broken = xi > 0 # rule
        slope_w = w - C * (y[broken] @ X[broken])     
        slope_b = -C * y[broken].sum()            

        step = lr / (1 + 0.01 * t)
        w = w - slope_w*step                              
        b = b - slope_b * step                             

    return w, b, costs

#use 1 svm for each pair of classes (45 pairs)
class MyLinearSVM:
    def __init__(self, C, lr, steps):
        self.C = C
        self.lr = lr
        self.steps = steps

    def fit(self, X, y):
        self.svms = []
        self.costs = np.zeros(self.steps)
        for i in range(10):
            for j in range(i + 1, 10):
                pair = (y == i) | (y == j)
                y_pair = np.where(y[pair] == i, 1, -1)
                w, b, costs = train_svm(X[pair], y_pair, self.C, self.lr, self.steps)
                self.svms.append((i, j, w, b))
                self.costs += np.array(costs) / 45

    def predict(self, X):
        votes = np.zeros((len(X), 10))
        for i, j, w, b in self.svms:
            positive = X @ w + b > 0
            votes[positive, i] += 1
            votes[~positive, j] += 1
        return votes.argmax(axis=1)  #most votes wins


#Define kernel generators
def poly(d):
    def kernel(A, B):
        return (A @ B.T + 1) ** d
    return kernel

def rbf(sigma):
    def kernel(A, B):
        distance2 = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1) - 2 * (A @ B.T)
        return np.exp(-distance2 / (2 * sigma ** 2))
    return kernel

#train any model and check it on the validation set
results = {}
def run(name, model):
    start = time.perf_counter()
    model.fit(x_tr_pca, y_tr)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    pred_val = model.predict(x_val_pca)
    predict_time = time.perf_counter() - start

    r = {"train": np.mean(model.predict(x_tr_pca) == y_tr), "val": np.mean(pred_val == y_val),
         "train_time": train_time, "predict_time": predict_time}
    text = f"{name:<28} train {r['train']:.3f}  val {r['val']:.3f}  time {train_time:.2f}s  predict {predict_time:.2f}s"

    if isinstance(model, MyLinearSVM):
        r["costs"] = model.costs
        text += f"  last cost {model.costs[-1]:.4g}"
    if isinstance(model, SVC):
        r["sv"] = len(model.support_)
        text += f"  support vectors {r['sv']}"

    results[name] = r
    print(text)


# tests i ran to choose hyperparameters

run_tests = False

if run_tests:
    #learning rate
    print("\nTEST 1")
    for lr in [0.001, 0.003, 0.01, 0.03, 0.1]:
        run(f"lr{lr}", MyLinearSVM(C=0.01, lr=lr, steps=1000))
    #best choice seems to be:0.01

    #steps
    print("\nTEST 2")
    for steps in [100, 300, 1000, 3000]:
        run(f"steps{steps}", MyLinearSVM(C=0.01, lr=0.01, steps=steps))
    #best choice seems to be:300

    #C and learning rate combo
    print("\nTEST 3")
    for C, lr in [(0.0001, 1), (0.001, 0.1), (0.01, 0.01), (0.1, 0.001), (1, 0.0001)]:
        run(f"linear C{C}", MyLinearSVM(C=C, lr=lr, steps=1000))
        print("cost every 50 steps: " + ", ".join(f"{c:.4g}" for c in results[f"linear C{C}"]["costs"][::50]))
    #best choice seems to be: 0.01, 0.01

    #poly degree and C
    print("\nTEST 4")
    for d, C in [(2, 0.00001), (2, 0.0001), (2, 0.001),
                 (3, 0.0000001), (3, 0.000001), (3, 0.00001),
                 (4, 0.000000001), (4, 0.00000001), (4, 0.0000001)]:
        run(f"poly d{d} C{C}", SVC(kernel=poly(d), C=C))
    #best choice seems to be: d2 C0.0001

    #rbf sigma
    print("\nTEST 5")
    for sigma in [3, 5, 7, 10, 20, 40]:
        run(f"rbf sigma{sigma} C1", SVC(kernel=rbf(sigma), C=1))
    #best choice seems to be:   7

    #rbf sigma and C
    print("\nTEST 6")
    for sigma in [7, 10, 14]:
        for C in [0.1, 1, 10, 100]:
            run(f"rbf sigma{sigma} C{C}", SVC(kernel=rbf(sigma), C=C))
    #best choice seems to be:  7 ,C1


# HYPERPARAMETERS
C_linear = 0.01
lr_linear = 0.01
steps_linear = 300
d_poly = 2
C_poly = 0.0001
sigma_rbf = 7
C_rbf = 1
hidden = 1024    #best from previus project




# -------------------------
# ----- FINAL RESULTS -----
# -------------------------
# MLP, 1 HIDDEN LAYER, HINGE LOSS FOR COMPARISON (written by claude)
class MLP:
    def __init__(self, hidden):
        self.hidden = hidden

    def fit(self, X, y):
        torch.manual_seed(0)
        X = torch.tensor(X)
        y = torch.tensor(y).long()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], self.hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden, 10))
        loss_function = torch.nn.MultiMarginLoss()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
        for epoch in range(20):
            for group in torch.randperm(len(X)).split(128):
                optimizer.zero_grad()
                loss = loss_function(self.net(X[group]), y[group])
                loss.backward()
                optimizer.step()

    def predict(self, X):
        with torch.no_grad():
            return self.net(torch.tensor(X)).argmax(dim=1).numpy()


#final run on the test data
n_final = 10000
y_final = y_train[:n_final]
pca = PCA(n_components = 0.91)
x_final = pca.fit_transform(x_train[:n_final])
x_test_pca = pca.transform(x_test)
print(f"\nFINAL, trained on {x_final.shape}, tested on {x_test_pca.shape}")

final_models = {
    f"my linear SVM C{C_linear}": MyLinearSVM(C=C_linear, lr=lr_linear, steps=steps_linear),
    f"SVM poly d{d_poly} C{C_poly}": SVC(kernel=poly(d_poly), C=C_poly),
    f"SVM rbf sigma{sigma_rbf} C{C_rbf}": SVC(kernel=rbf(sigma_rbf), C=C_rbf),
    "1-NN": KNeighborsClassifier(1),
    "3-NN": KNeighborsClassifier(3),
    "Nearest centroid": NearestCentroid(),
    f"MLP {hidden}": MLP(hidden),
}
for name, model in final_models.items():
    start = time.perf_counter()
    model.fit(x_final, y_final)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    pred = model.predict(x_test_pca)
    predict_time = time.perf_counter() - start

    train_acc = np.mean(model.predict(x_final) == y_final)
    print(f"{name:<28} train {train_acc:.3f}  test {np.mean(pred == y_test):.3f}  "
         f"time {train_time:.2f}s  predict {predict_time:.2f}s")
    if "rbf" in name:
        pred_rbf = pred

#confusion matrix
matrix = np.zeros((10, 10), dtype=int)
np.add.at(matrix, (y_test, pred_rbf), 1)
print("\nCONFUSION MATRIX of the RBF SVM (row = true class, column = predicted)")
for row in matrix:
    print(" ".join(f"{n:4d}" for n in row))

#examples of right and wrong predictions
names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
rng = np.random.default_rng(0)
right = rng.choice(np.where(pred_rbf == y_test)[0], 6, replace=False)
wrong = rng.choice(np.where(pred_rbf != y_test)[0], 6, replace=False)
fig, axes = plt.subplots(2, 6, figsize=(12, 4.8))
for ax, i in zip(axes.flat, np.concatenate([right, wrong])):
    ax.imshow(x_test[i].reshape(3, 32, 32).transpose(1, 2, 0))
    ax.set_title(f"true: {names[y_test[i]]}\npredicted: {names[pred_rbf[i]]}", fontsize=10,
                 color="green" if pred_rbf[i] == y_test[i] else "red")
    ax.axis("off")
plt.tight_layout()
plt.savefig("examples.png", dpi=150)
print("\nsaved: examples.png")


#extra run: best svm with more images
n_more = 50000
pca = PCA(n_components = 0.91)
x_more = pca.fit_transform(x_train[:n_more])
start = time.perf_counter()
model = SVC(kernel="rbf", gamma=1 / (2 * sigma_rbf ** 2), C=C_rbf, cache_size=2000)
model.fit(x_more, y_train[:n_more])
print("rbf with", n_more, "images, time:", time.perf_counter() - start)
print("test:", model.score(pca.transform(x_test), y_test))