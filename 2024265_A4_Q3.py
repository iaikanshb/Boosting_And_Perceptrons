import numpy as np
import matplotlib.pyplot as plt

np.random.seed(69)

def generate_dataset(cov_scale):
    mean_neg = np.array([-3, -3])
    mean_pos = np.array([3, 3])
    cov = np.eye(2) * cov_scale
    x_neg = np.random.multivariate_normal(mean_neg, cov, 200)
    y_neg = -np.ones(200)
    x_pos = np.random.multivariate_normal(mean_pos, cov, 200)
    y_pos = np.ones(200)
    x = np.vstack((x_neg, x_pos))
    y = np.hstack((y_neg, y_pos))
    return x, y

def split_data(x, y):
    idx_neg = np.where(y == -1)[0]
    idx_pos = np.where(y == 1)[0]
    np.random.shuffle(idx_neg)
    np.random.shuffle(idx_pos)
    # 70-30 split (140 train, 60 val per class out of 200)
    train_idx = np.hstack((idx_neg[:140], idx_pos[:140]))
    val_idx = np.hstack((idx_neg[140:], idx_pos[140:]))
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]

def train_perceptron(x_train, y_train, x_val, y_val, eta=0.01, max_epochs=300):
    w = np.zeros(2)
    b = 0.0
    errors_per_epoch = []
    converged_epoch = None
    for epoch in range(max_epochs):
        errors = 0
        for i in range(x_train.shape[0]):
            xi = x_train[i]
            yi = y_train[i]
            if yi * (np.dot(w, xi) + b) <= 0:
                w += eta * yi * xi
                b += eta * yi
                errors += 1
        errors_per_epoch.append(errors)
        # early stopping condition
        if errors == 0:
            converged_epoch = epoch + 1
            break
    # evaluate on validation set
    val_preds = np.sign(np.dot(x_val, w) + b)
    val_preds[val_preds == 0] = -1 
    val_acc = np.mean(val_preds == y_val)
    return w, b, errors_per_epoch, converged_epoch, val_acc

def plot_boundary(x_train, y_train, x_val, y_val, w, b, dataset_name):
    plt.figure(figsize=(10, 6))
    plt.scatter(x_train[y_train == -1][:, 0], x_train[y_train == -1][:, 1], color='red', marker='o', label='Train -1', alpha=0.5)
    plt.scatter(x_train[y_train == 1][:, 0], x_train[y_train == 1][:, 1], color='blue', marker='o', label='Train +1', alpha=0.5)
    plt.scatter(x_val[y_val == -1][:, 0], x_val[y_val == -1][:, 1], color='darkred', marker='x', label='Val -1', s=80)
    plt.scatter(x_val[y_val == 1][:, 0], x_val[y_val == 1][:, 1], color='navy', marker='x', label='Val +1', s=80)
    # drawing the decision boundary w0*x + w1*y + b = 0 -> y = -(w0*x + b)/w1
    x_min, x_max = x_train[:, 0].min() - 1, x_train[:, 0].max() + 1
    if w[1] != 0:
        y_min = -(w[0] * x_min + b) / w[1]
        y_max = -(w[0] * x_max + b) / w[1]
        plt.plot([x_min, x_max], [y_min, y_max], 'k--', linewidth=2, label='Decision Boundary')
    plt.title(f'Decision Boundary - {dataset_name}')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    print("generating datasets...")
    x_A, y_A = generate_dataset(cov_scale=1)
    x_B, y_B = generate_dataset(cov_scale=3)
    
    xA_train, yA_train, xA_val, yA_val = split_data(x_A, y_A)
    xB_train, yB_train, xB_val, yB_val = split_data(x_B, y_B)
    
    print("\ntraining on Dataset A (Cov = I)...")
    wA, bA, errs_A, conv_A, val_acc_A = train_perceptron(xA_train, yA_train, xA_val, yA_val)
    print(f"convergence epoch: {conv_A if conv_A else 'Did not converge (hit max 300)'}")
    print(f"validation accuracy: {val_acc_A:.4f}")
    plot_boundary(xA_train, yA_train, xA_val, yA_val, wA, bA, "Dataset A")
    
    print("\ntraining on Dataset B (Cov = 3I)...")
    wB, bB, errs_B, conv_B, val_acc_B = train_perceptron(xB_train, yB_train, xB_val, yB_val)
    print(f"convergence epoch: {conv_B if conv_B else 'Did not converge (hit max 300)'}")
    print(f"validation accuracy: {val_acc_B:.4f}")
    plot_boundary(xB_train, yB_train, xB_val, yB_val, wB, bB, "Dataset B")
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(errs_A) + 1), errs_A, marker='o', label='Dataset A (Cov = I)', alpha=0.8)
    plt.plot(range(1, len(errs_B) + 1), errs_B, marker='s', label='Dataset B (Cov = 3I)', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Misclassifications')
    plt.title('Misclassifications per Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
