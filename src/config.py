import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), 'archive')
TRAIN_DIR = os.path.join(DATA_DIR, 'resized train 19')
TEST_DIR = os.path.join(DATA_DIR, 'resized test 19')
TRAIN_LABELS_CSV = os.path.join(DATA_DIR, 'labels', 'trainLabels19.csv')
TEST_LABELS_CSV = os.path.join(DATA_DIR, 'labels', 'testImages19.csv')
MODEL_SAVE_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'model_default.pth')
ADVANCED_MODEL_SAVE_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'model_advanced.pth')
METRICS_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'metrics_comparison.json')

# Hyperparameters
BATCH_SIZE = 16 # Reduced for advanced model complexity
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10
NUM_CLASSES = 5
IMAGE_SIZE = (224, 224) # EfficientNet typically uses 224x224 or larger
DEVICE = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'

# Labels mapping (based on Kaggle dataset)
# 0 - No DR
# 1 - Mild
# 2 - Moderate
# 3 - Severe
# 4 - Proliferative DR
CLASS_LABELS = {
    0: 'No DR',
    1: 'Mild',
    2: 'Moderate',
    3: 'Severe',
    4: 'Proliferative DR'
}
