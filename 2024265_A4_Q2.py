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

class StumpSSR:
    def __init__(self):
        self.idx = None
        self.thresh = None
        self.c_left = None
        self.c_right = None

def precompute_splits(x, max_splits=1000):
    n, d = x.shape
    mids_list = []
    masks_list = []
    n_left_list = []
    n_right_list = []
    valid_mask_list = []
    
    for i in range(d):
        f_vals = x[:, i]
        unique_vals = np.sort(np.unique(f_vals))
        mids = (unique_vals[:-1] + unique_vals[1:]) / 2
        
        if len(mids) > max_splits:
            mids = np.random.choice(mids, max_splits, replace=False)
            
        left_masks = f_vals[:, None] <= mids[None, :] 
        
        n_left = np.sum(left_masks, axis=0)
        n_right = n - n_left
        valid_mask = (n_left > 0) & (n_right > 0)
        
        mids_list.append(mids)
        masks_list.append(left_masks)
        n_left_list.append(n_left)
        n_right_list.append(n_right)
        valid_mask_list.append(valid_mask)
        
    return mids_list, masks_list, n_left_list, n_right_list, valid_mask_list

def get_stump_ssr_fast(targets, mids_list, masks_list, n_left_list, n_right_list, valid_mask_list):
    d = len(mids_list)
    best_score = -float('inf') 
    best_stump = StumpSSR()
    
    total_sum = np.sum(targets)
    
    for i in range(d):
        mids = mids_list[i]
        left_masks = masks_list[i]
        n_left = n_left_list[i]
        n_right = n_right_list[i]
        valid_mask = valid_mask_list[i]
        
        sum_left = targets @ left_masks
        sum_right = total_sum - sum_left
        
        scores = np.zeros_like(mids, dtype=float)
        scores[valid_mask] = (sum_left[valid_mask]**2 / n_left[valid_mask]) + \
                             (sum_right[valid_mask]**2 / n_right[valid_mask])
        
        max_idx = np.argmax(scores)
        if scores[max_idx] > best_score:
            best_score = scores[max_idx]
            best_stump.idx = i
            best_stump.thresh = mids[max_idx]
            best_stump.c_left = sum_left[max_idx] / n_left[max_idx] if n_left[max_idx] > 0 else 0
            best_stump.c_right = sum_right[max_idx] / n_right[max_idx] if n_right[max_idx] > 0 else 0
            
    return best_stump

def predict_stump_ssr(stump, x):
    preds = np.zeros(x.shape[0])
    left_mask = x[:, stump.idx] <= stump.thresh
    preds[left_mask] = stump.c_left
    preds[~left_mask] = stump.c_right
    return preds

def gradient_boosting(x_train, y_train, x_val, y_val, mids_list, masks_list, n_left_list, n_right_list, valid_mask_list, num_trees=300, eta=0.01):
    n = x_train.shape[0]
    
    f_train = np.zeros(n)
    f_val = np.zeros(x_val.shape[0])
    
    stumps = []
    val_mses = []
    train_mses = []
    
    for m in range(num_trees):
        #using pseudo labels / neg gradient of absolute loss
        pseudo_y = np.sign(y_train - f_train)
        
        stump = get_stump_ssr_fast(pseudo_y, mids_list, masks_list, n_left_list, n_right_list, valid_mask_list)
        stumps.append(stump)
        
        train_preds = predict_stump_ssr(stump, x_train)
        f_train += eta * train_preds
        
        val_preds = predict_stump_ssr(stump, x_val)
        f_val += eta * val_preds
        
        train_mse = np.mean((y_train - f_train)**2)
        val_mse = np.mean((y_val - f_val)**2)
        
        train_mses.append(train_mse)
        val_mses.append(val_mse)
            
    return stumps, train_mses, val_mses

def eval_gbm_test(stumps, x_test, y_test, best_m, eta):
    f_test = np.zeros(x_test.shape[0])
    for i in range(best_m):
        f_test += eta * predict_stump_ssr(stumps[i], x_test)
    return np.mean((y_test - f_test)**2)

if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = pca()
    print("\nprecomputing split masks and counts")
    mids_list, masks_list, n_left_list, n_right_list, valid_mask_list = precompute_splits(x_train, max_splits=1000)
    
    eta_main = 0.01
    print(f"\ntraining gbm with eta = {eta_main}...")
    stumps, train_mses, val_mses = gradient_boosting(
        x_train, y_train, x_val, y_val, 
        mids_list, masks_list, n_left_list, n_right_list, valid_mask_list, 
        num_trees=300, eta=eta_main
    )
    
    best_iter = np.argmin(val_mses)
    best_val_mse = val_mses[best_iter]
    print(f"best iteration: {best_iter + 1} with val mse: {best_val_mse:.4f}")
    
    test_mse = eval_gbm_test(stumps, x_test, y_test, best_iter + 1, eta_main)
    print(f"test mse at best iteration: {test_mse:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 301), val_mses, color='orange', linewidth=2, label='val mse')
    plt.axvline(x=best_iter + 1, color='red', linestyle='--', label=f'best iter ({best_iter + 1})')
    plt.xlabel('number of trees')
    plt.ylabel('mse')
    plt.title(f'gbm validation mse vs trees (eta={eta_main})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    print("\n--- running different learning rates ---")
    etas = [0.001, 0.01, 0.1, 0.2, 0.5, 1]
    
    plt.figure(figsize=(12, 8))
    
    for e in etas:
        print(f"training eta = {e}...")
        s, t_mse, v_mse = gradient_boosting(
            x_train, y_train, x_val, y_val, 
            mids_list, masks_list, n_left_list, n_right_list, valid_mask_list, 
            num_trees=300, eta=e
        )
        b_iter = np.argmin(v_mse)
        test_m = eval_gbm_test(s, x_test, y_test, b_iter + 1, e)
        print(f"  best iter: {b_iter + 1} | val mse: {v_mse[b_iter]:.4f} | test mse: {test_m:.4f}")
        
        plt.plot(range(1, 301), v_mse, label=f'eta={e}')
        
    plt.xlabel('number of trees')
    plt.ylabel('validation mse')
    plt.title('gbm validation mse for different learning rates')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
