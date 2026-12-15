import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ego_stereo.models import FFS, GLOVE, ROOT, model_path, verify


class ModelPathTests(TestCase):
    def test_default(self):
        with patch.dict(os.environ, {"EGO_MODELS_DIR": ""}):
            self.assertEqual(model_path(FFS), ROOT / "models" / FFS)

    def test_external_folder(self):
        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"EGO_MODELS_DIR": folder}),
        ):
            path = Path(folder) / GLOVE
            self.assertEqual(model_path(GLOVE), path)
            with self.assertRaisesRegex(FileNotFoundError, "EGO_MODELS_DIR"):
                verify(GLOVE)
            path.parent.mkdir()
            path.write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                verify(GLOVE)
