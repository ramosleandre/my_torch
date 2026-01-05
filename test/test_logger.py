#!/usr/bin/env python3
import unittest
import sys
import os
import tempfile
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.utils.logger import TrainingLogger, load_log, list_logs


class TestTrainingLogger(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.logger = TrainingLogger('test_model', log_dir=self.temp_dir)

    def tearDown(self):
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_init_creates_log_dir(self):
        self.assertTrue(os.path.exists(self.temp_dir))

    def test_init_model_name(self):
        self.assertEqual(self.logger.model_name, 'test_model')

    def test_log_epoch_stores_metrics(self):
        self.logger.log_epoch(1, train_loss=0.5, train_acc=0.8)
        self.assertEqual(len(self.logger.epochs), 1)
        self.assertEqual(self.logger.train_losses[0], 0.5)
        self.assertEqual(self.logger.train_accs[0], 0.8)

    def test_log_multiple_epochs(self):
        self.logger.log_epoch(1, train_loss=0.5)
        self.logger.log_epoch(2, train_loss=0.4)
        self.logger.log_epoch(3, train_loss=0.3)
        self.assertEqual(len(self.logger.epochs), 3)

    def test_log_epoch_with_validation(self):
        self.logger.log_epoch(1, train_loss=0.5, val_loss=0.6, val_acc=0.75)
        self.assertEqual(self.logger.val_losses[0], 0.6)
        self.assertEqual(self.logger.val_accs[0], 0.75)

    def test_log_epoch_with_lr(self):
        self.logger.log_epoch(1, train_loss=0.5, lr=0.001)
        self.assertEqual(self.logger.learning_rates[0], 0.001)

    def test_log_epoch_extra_metrics(self):
        self.logger.log_epoch(1, train_loss=0.5, custom_metric=0.99)
        self.assertIn('custom_metric', self.logger.extra_metrics)
        self.assertEqual(self.logger.extra_metrics['custom_metric'][0], 0.99)


class TestLoggerSave(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.logger = TrainingLogger('test_model', log_dir=self.temp_dir)

    def tearDown(self):
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_save_creates_file(self):
        self.logger.log_epoch(1, train_loss=0.5)
        filepath = self.logger.save()
        self.assertTrue(os.path.exists(filepath))

    def test_save_is_valid_json(self):
        self.logger.log_epoch(1, train_loss=0.5)
        filepath = self.logger.save()
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.assertIsInstance(data, dict)

    def test_save_contains_model_name(self):
        self.logger.log_epoch(1, train_loss=0.5)
        filepath = self.logger.save()
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.assertEqual(data['model_name'], 'test_model')

    def test_save_contains_metrics(self):
        self.logger.log_epoch(1, train_loss=0.5)
        filepath = self.logger.save()
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.assertIn('metrics', data)
        self.assertIn('train_loss', data['metrics'])


class TestLoadLog(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.logger = TrainingLogger('test_model', log_dir=self.temp_dir)
        self.logger.log_epoch(1, train_loss=0.5, val_acc=0.8)
        self.filepath = self.logger.save()

    def tearDown(self):
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_load_log_returns_dict(self):
        data = load_log(self.filepath)
        self.assertIsInstance(data, dict)

    def test_load_log_contains_metrics(self):
        data = load_log(self.filepath)
        self.assertEqual(data['metrics']['train_loss'][0], 0.5)
        self.assertEqual(data['metrics']['val_acc'][0], 0.8)


class TestListLogs(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_list_logs_empty_dir(self):
        logs = list_logs(self.temp_dir)
        self.assertEqual(len(logs), 0)

    def test_list_logs_with_logs(self):
        logger = TrainingLogger('model1', log_dir=self.temp_dir)
        logger.log_epoch(1, train_loss=0.5)
        logger.save()
        logs = list_logs(self.temp_dir)
        self.assertEqual(len(logs), 1)

    def test_list_logs_nonexistent_dir(self):
        logs = list_logs('/nonexistent/path')
        self.assertEqual(len(logs), 0)


if __name__ == '__main__':
    unittest.main()
