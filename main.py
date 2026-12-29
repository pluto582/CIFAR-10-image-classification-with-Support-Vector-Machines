import numpy as np 
import torch
import pickle
import time
from sklearn.decomposition import PCA
from sklearn.svm import SVC

filePath = "cifar-10-batches-py"
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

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
n_val = 2000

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

#make showing results easier
def show(name, pred_tr, pred_val, train_time, predict_time, steps="-", sv="-"):
    print(f"{name}, {np.mean(pred_tr == y_tr):.3f}, {np.mean(pred_val == y_val):.3f}, "
          f"{train_time:.3f}, {predict_time:.3f}, {steps}, {sv}")
print("method, train, validation, train time, predict time, steps, support vectors")

#train & test time
#use 1 svm for each class
steps = 1000
cost_lines = []
for C in [0.001, 0.01, 0.1, 1]:
    train_time = 0
    predict_time = 0
    mean_costs = np.zeros(steps)
    scores_tr = np.zeros((n_train, 10))
    scores_val = np.zeros((n_val, 10))
    for k in range(10):
        y_k = np.where(y_tr == k, 1, -1)

        start = time.perf_counter()
        w, b, costs = train_svm(x_tr_pca, y_k, C, lr=0.0001 / C, steps=steps)
        train_time += time.perf_counter() - start

        start = time.perf_counter()
        scores_val[:, k] = x_val_pca @ w + b
        predict_time += time.perf_counter() - start

        scores_tr[:, k] = x_tr_pca @ w + b
        mean_costs += np.array(costs) / 10    #average cost of the 10 SVMs
    show(f"my linear SVM C={C}", scores_tr.argmax(axis=1), scores_val.argmax(axis=1),
         train_time, predict_time, steps * 10)
    cost_lines.append(f"C={C}: " + ", ".join(f"{c:.1f}" for c in mean_costs[::100]))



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

#Models created using external library, since i already created an SVM that can run without a kernel
models = {
    "SVM poly d=2 C=0.0001": SVC(kernel=poly(2), C=0.0001),
    "SVM poly d=3 C=0.000001": SVC(kernel=poly(3), C=0.000001),
    "SVM rbf sigma=5 C=1": SVC(kernel=rbf(5), C=1),
    "SVM rbf sigma=7 C=0.1": SVC(kernel=rbf(7), C=0.1),
    "SVM rbf sigma=7 C=1": SVC(kernel=rbf(7), C=1),
    "SVM rbf sigma=7 C=10": SVC(kernel=rbf(7), C=10),
    "SVM rbf sigma=20 C=1": SVC(kernel=rbf(20), C=1),
    # the methods to compare with
    "1-NN": KNeighborsClassifier(1),
    "3-NN": KNeighborsClassifier(3),
    "Nearest centroid": NearestCentroid(),
}
#train all models
for name, model in models.items():
    start = time.perf_counter()
    model.fit(x_tr_pca, y_tr)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    pred_val = model.predict(x_val_pca)
    predict_time = time.perf_counter() - start

    if name.startswith("SVM"):
        show(name, model.predict(x_tr_pca), pred_val, train_time, predict_time,model.n_iter_.sum(), len(model.support_))
    else:
        show(name, model.predict(x_tr_pca), pred_val, train_time, predict_time)

# MLP, 1 HIDDEN LAYER, HINGE LOSS FOR COMPARISSON (written by claude)
torch.manual_seed(0)    #same random start every time
X = torch.tensor(x_tr_pca)
y = torch.tensor(y_tr)

net = torch.nn.Sequential(
    torch.nn.Linear(X.shape[1], 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 10))
loss_function = torch.nn.MultiMarginLoss()    # hinge loss for many classes
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

mlp_steps = 0
start = time.perf_counter()
for epoch in range(20):
    for group in torch.randperm(n_train).split(128):    # 128 random images at a time
        optimizer.zero_grad()
        loss = loss_function(net(X[group]), y[group])
        loss.backward()
        optimizer.step()
        mlp_steps += 1
train_time = time.perf_counter() - start

start = time.perf_counter()
pred_val = net(torch.tensor(x_val_pca)).argmax(dim=1).numpy()
predict_time = time.perf_counter() - start

pred_tr = net(X).argmax(dim=1).numpy()
show("MLP", pred_tr, pred_val, train_time, predict_time, mlp_steps)

print("\ncost every 100 steps (average of the 10 SVMs)")
for line in cost_lines:
    print(line)