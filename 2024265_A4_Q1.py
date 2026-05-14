import numpy as np
import os 
import matplotlib.pyplot as plt
np.random.seed(69)

def load_data():
    path = os.path.join("data","mnist.npz")
    with np.load(path) as data: 
        return data['x_train'],data['y_train'],data['x_test'],data['y_test']
def pca():
    x_train, y_train, x_test, y_test = load_data()
    ftrainx = x_train.reshape(x_train.shape[0],-1)/255.0
    ftestx = x_test.reshape(x_test.shape[0],-1)/255.0

    train_indices = (y_train == 4) | (y_train == 9)
    test_indices = (y_test == 4) | (y_test ==9)
    #takign relevant xy
    x_train = ftrainx[train_indices]
    y_train = np.where(y_train[train_indices] == 4,-1,1)
    x_test = ftestx[test_indices]
    y_test = np.where(y_test[test_indices] == 4,-1,1)

    index_negative = np.where(y_train == -1)[0]
    index_positive = np.where(y_train == 1)[0]

    val_indices = np.hstack((index_negative[:1000],index_positive[:1000]))
    train_indices = np.hstack((index_negative[1000:],index_positive[1000:]))
    np.random.shuffle(train_indices)

    x_val, y_val = x_train[val_indices],y_train[val_indices]
    x_train, y_train = x_train[train_indices],y_train[train_indices]
    print(f"Train set shape {x_train.shape}, Validation set shape {x_val.shape}, Test set shape: {x_test.shape}")

    #PCA on training data
    mean = np.mean(x_train, axis = 0)
    x_train_c = x_train - mean 
    cov_matrix = np.cov(x_train_c, rowvar=False)
    eigen_vals, eigen_vecs = np.linalg.eigh(cov_matrix)
    #sort and take top 5
    sorted_idx = np.argsort(eigen_vals)[::-1]
    w = eigen_vecs[:, sorted_idx][:, :5]
    #project everything
    x_train_pca = np.dot(x_train_c, w)
    x_val_pca = np.dot(x_val - mean, w)
    x_test_pca = np.dot(x_test - mean, w)
    return x_train_pca, y_train, x_val_pca, y_val, x_test_pca, y_test
class Stump:
    def __init__(self):
        self.idx = None
        self.thresh = None
        self.left = None
        self.right = None
        self.alpha = None

def get_stump(x, y, w):
    n, d = x.shape
    best_err = float('inf')
    best_stump = Stump()
    #precomputing to vectorise instead of nested loops
    w_y = w * y
    total_w_y = np.sum(w_y)
    for i in range(d):
        f_vals = x[:, i]
        unique_vals = np.sort(np.unique(f_vals))
        mids = (unique_vals[:-1] + unique_vals[1:]) / 2
        if len(mids) > 1000:
            mids = np.random.choice(mids, 1000, replace=False)
        #broadcasting masks
        left_masks = f_vals[:, None] <= mids[None, :] 
        left_sums = w_y @ left_masks 
        right_sums = total_w_y - left_sums 
        left_preds = np.where(left_sums >= 0, 1, -1)
        right_preds = np.where(right_sums >= 0, 1, -1)
        #fast error calc since sum(weights) = 1
        margins = left_preds * left_sums + right_preds * right_sums
        errs = 0.5 * (1 - margins)
        min_idx = np.argmin(errs)
        if errs[min_idx] < best_err:
            best_err = errs[min_idx]
            best_stump.idx = i
            best_stump.thresh = mids[min_idx]
            best_stump.left = left_preds[min_idx]
            best_stump.right = right_preds[min_idx]
    return best_stump, best_err

def predict_stump(stump, x):
    preds = np.ones(x.shape[0])
    left_mask = x[:, stump.idx] <= stump.thresh
    preds[left_mask] = stump.left
    preds[~left_mask] = stump.right
    return preds

def adaboost(x_train, y_train, x_val, y_val, num_trees=300):
    n = x_train.shape[0]
    w = np.ones(n) / n
    stumps = []
    val_accs = []
    val_preds_sum = np.zeros(x_val.shape[0])
    for m in range(num_trees):
        stump, err = get_stump(x_train, y_train, w)
        err = np.clip(err, 1e-10, 1 - 1e-10)
        alpha = 0.5 * np.log((1 - err) / err)
        stump.alpha = alpha
        stumps.append(stump)
        train_preds = predict_stump(stump, x_train)
        w = w * np.exp(-alpha * y_train * train_preds)
        w = w / np.sum(w)
        val_preds_sum += alpha * predict_stump(stump, x_val)
        acc = np.mean(np.sign(val_preds_sum) == y_val)
        val_accs.append(acc)
        if (m+1) % 50 == 0:
            print(f"tree {m+1}/{num_trees} | err: {err:.4f} | val acc: {acc:.4f}")
    return stumps, val_accs

def eval_test(stumps, x_test, y_test, best_m):
    test_preds_sum = np.zeros(x_test.shape[0])
    for i in range(best_m):
        test_preds_sum += stumps[i].alpha * predict_stump(stumps[i], x_test)
    return np.mean(np.sign(test_preds_sum) == y_test)

if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = pca()
    stumps, val_accs = adaboost(x_train, y_train, x_val, y_val, num_trees=300)
    best_iter = np.argmax(val_accs)
    best_val_acc = val_accs[best_iter]
    print(f"\nbest iteration: {best_iter + 1} with val acc: {best_val_acc:.4f}")
    test_acc = eval_test(stumps, x_test, y_test, best_iter + 1)
    print(f"test acc at best iteration: {test_acc:.4f}")
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 301), val_accs, color='blue', linewidth=2)
    plt.axvline(x=best_iter + 1, color='red', linestyle='--', label=f'Best Iteration ({best_iter + 1})')
    plt.xlabel('number of trees')
    plt.ylabel('validation accuracy')
    plt.title('adaboost validation acc vs trees')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
