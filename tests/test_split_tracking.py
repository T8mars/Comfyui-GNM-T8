"""A failed optional encoder must never advance the recurrent crop."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from gnmstudio.cuda import landmarks as lm


class SplitSafety(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        model = Path(directory.name)/'model.tflite'
        model.write_bytes(b'fake')
        self.ref = Mock(return_value={'points': np.array([1.], np.float32)})
        self.next_ref = Mock(return_value=self.ref.return_value)
        self.encoder = Mock(return_value={'feature': np.zeros(1)})
        self.decoder = Mock()
        self.decoder.get_tensor.return_value = np.array([1.], np.float32)
        self.file = model
        self.factory = Mock(return_value=self.next_ref)
        for p in (
            patch.object(lm.assets, 'files_for', return_value={'model.tflite':hashlib.sha256(b'fake').hexdigest()}),
            patch.object(lm, 'CudaBackend', return_value=self.encoder),
            patch.object(lm, '_tail', return_value=(self.decoder, {'points': 8})),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.image = {'image':np.zeros((1,448,448,3), np.uint8)}

    def model(self):
        result = lm.SplitLandmarks(self.ref,self.file,4,reopen=self.factory)
        self.addCleanup(result.close)
        self.assertEqual(result.compared, 2)
        return result

    def test_first_real_crop_one_ulp_difference_stays_on_cpu(self):
        unit = self.model()
        self.decoder.get_tensor.return_value = np.nextafter(np.array([1.],np.float32),np.float32(2))
        for _ in range(3):
            self.assertIs(unit(self.image, signature=lm.SIGNATURE),self.ref.return_value)
        self.assertFalse(unit.active)
        self.assertEqual((unit.compared,unit.runs), (2,0))
        self.assertEqual(self.encoder.call_count,3)
        self.encoder.close.assert_called_once()
        self.factory.assert_not_called()
        self.ref.close.assert_not_called()
        unit.close()
        self.ref.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            unit(self.image, signature=lm.SIGNATURE)

    def test_driver_error_retries_same_image_once_without_duplicate_resources(self):
        unit = self.model()
        for _ in range(2):
            result = unit(self.image,signature=lm.SIGNATURE)
            np.testing.assert_array_equal(result['points'],1.)
        self.ref.close.assert_called_once()
        self.assertEqual((unit.compared,unit.runs), (3,2))
        self.encoder.side_effect = RuntimeError('simulation')
        self.assertIs(unit(self.image, signature=lm.SIGNATURE),self.next_ref.return_value)
        self.assertIs(self.next_ref.call_args.args[0],self.image)
        unit(self.image,signature=lm.SIGNATURE)
        self.assertEqual(self.next_ref.call_count,2)
        self.assertFalse(unit.active)
        self.factory.assert_called_once()
        unit.close()
        unit.close()
        self.encoder.close.assert_called_once()
        self.next_ref.close.assert_called_once()

    def test_mismatched_initial_probe_releases_gpu_only(self):
        self.decoder.get_tensor.return_value = np.array([np.nan],np.float32)
        with self.assertRaises(RuntimeError):
            self.model()
        self.encoder.close.assert_called_once()
        self.ref.close.assert_not_called()

    def test_corrupt_weight_never_used(self):
        self.file.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.model()
        self.encoder.assert_not_called()
        self.ref.assert_not_called()

    def test_failure_restoring_model_is_reported(self):
        unit = self.model()
        unit(self.image,signature=lm.SIGNATURE)
        self.encoder.side_effect = RuntimeError()
        self.factory.side_effect = ValueError('modified weights')
        with self.assertRaisesRegex(ValueError,'modified'):
            unit(self.image,signature=lm.SIGNATURE)
        self.assertFalse(unit.active)
        self.next_ref.assert_not_called()
