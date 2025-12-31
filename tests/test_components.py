import unittest
import torch
import sys
import os

# Add src to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from model import get_model
import config

class TestModel(unittest.TestCase):
    def test_model_output_shape(self):
        """Test if the model outputs the correct shape for given batch."""
        model = get_model(pretrained=False)
        dummy_input = torch.randn(2, 3, 224, 224) # Batch size 2
        output = model(dummy_input)
        self.assertEqual(output.shape, (2, config.NUM_CLASSES))

    def test_config_paths(self):
        """Test if config paths are strings."""
        self.assertIsInstance(config.DATA_DIR, str)
        self.assertIsInstance(config.MODEL_SAVE_PATH, str)

if __name__ == '__main__':
    unittest.main()
