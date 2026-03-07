from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split

# Common Transform
transform = transforms.ToTensor()


def get_digit_subset(dataset, digits=[0, 1]):
    # Using torch.logical_or for clarity
    mask = (dataset.targets == digits[0]) | (dataset.targets == digits[1])
    indices = mask.nonzero(as_tuple=False).view(-1)
    return Subset(dataset, indices)

def get_dataloaders():
    # Load Base Datasets
    full_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    full_test = datasets.MNIST(root='./data', train=False, download=True, transform=transform)


    # --- SETUP 2-DIGIT LOADERS ---
    train_2d = get_digit_subset(full_train, [0, 1])
    test_2d_raw = get_digit_subset(full_test, [0, 1])

    # Split 2-digit test into val/test
    v_size_2d = len(test_2d_raw) // 2
    val_2d, test_2d = random_split(test_2d_raw, [v_size_2d, len(test_2d_raw) - v_size_2d])

    train_loader_2d = DataLoader(train_2d, batch_size=128, shuffle=True)
    val_loader_2d   = DataLoader(val_2d, batch_size=128, shuffle=False)
    
    # --- SETUP 10-DIGIT LOADERS ---

    # Split full test into val/test
    v_size_all = len(full_test) // 2
    val_all, test_all = random_split(full_test, [v_size_all, len(full_test) - v_size_all])

    train_loader_all = DataLoader(full_train, batch_size=128, shuffle=True)
    val_loader_all   = DataLoader(val_all, batch_size=128, shuffle=False)
    
    return train_loader_2d, val_loader_2d, test_2d, train_loader_all, val_loader_all, test_all


